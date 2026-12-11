"""Bind a behavior plan to saved company data and materialize its private additions."""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, timedelta
from decimal import Decimal
from typing import Literal, Self

from pydantic import (
    AwareDatetime,
    Field,
    JsonValue,
    PrivateAttr,
    TypeAdapter,
    ValidationInfo,
    model_validator,
)

from ...initial_state import check_initial_state
from ...models import ContractModel, DomainModel, EntityName, JsonObject, NonBlankText
from ...runtime.domain_store import DomainRows, create_domain_store
from ...runtime.seeds import stable_id
from ...scenarios import (
    HistoricalEvent,
    ParticipantEmail,
    SlackChannelName,
    WorldBackground,
)
from ...task_plans import (
    EvidencePresent,
    RecordPresent,
    ResponseSent,
    TaskPlan,
    ValueSource,
)
from ..verifiers import value_for
from .search import Candidate, SearchClues, SearchResult


class NewRecord(ContractModel):
    key: NonBlankText
    entity: EntityName
    fields: JsonObject


class NewMessage(ContractModel):
    key: NonBlankText
    app: Literal["gmail", "slack"] = "gmail"
    sender: ParticipantEmail
    recipient: ParticipantEmail
    subject: NonBlankText
    text: NonBlankText
    at: AwareDatetime
    thread_id: NonBlankText | None = None
    channel: SlackChannelName | None = None


@dataclass(frozen=True)
class CaseRequest:
    domain: DomainModel
    plan: TaskPlan
    background: WorldBackground
    seed: str
    historical_days: int


@dataclass(frozen=True)
class PopulatedCase:
    background: WorldBackground
    ids: dict[str, str]
    facts: dict[str, JsonObject]
    signals: dict[str, JsonObject]
    search: SearchResult | None


def add_case_records(
    request: CaseRequest, rows: DomainRows, additions: list[NewRecord]
) -> dict[str, str]:
    ids = {
        record.key: stable_id(request.seed, f"record/{record.key}")
        for record in additions
    }
    existing_ids = {row["id"] for group in rows.values() for row in group}
    if len(ids) != len(additions) or ids.keys() & existing_ids:
        raise ValueError(
            "New record keys must be unique and distinct from existing IDs"
        )
    for record in additions:
        entity = request.domain.entities.get(record.entity)
        if entity is None or not record.fields.keys() <= entity.fields.keys():
            raise ValueError(f"Unknown entity or field on {record.key}")
        row = dict(record.fields)
        for name, spec in entity.fields.items():
            if spec.type == "reference" and isinstance(ref := row.get(name), str):
                row[name] = ids.get(ref, ref)
        group = rows.setdefault(record.entity, [])
        if any(
            all(old.get(name) == row.get(name) for name in entity.fields)
            for old in group
        ):
            raise ValueError(
                f"Reuse the existing {record.entity} row instead of duplicating {record.key}"
            )
        if (entity.population_role or record.entity) in {"customers", "employees"}:
            email = row.get("email")
            if isinstance(email, str) and any(
                isinstance(old_email := old.get("email"), str)
                and old_email.casefold() == email.casefold()
                for old in group
            ):
                raise ValueError(
                    f"Reuse the existing {record.entity} record for {email}"
                )
        group.append({**row, "id": ids[record.key]})
    if additions:
        try:
            create_domain_store(request.domain, rows).close()
        except sqlite3.IntegrityError as error:
            raise ValueError(
                f"New records violate a database constraint: {error}"
            ) from error
    return ids


def bind_case_records(
    plan: TaskPlan, rows: DomainRows, ids: dict[str, str]
) -> dict[str, JsonObject]:
    roles = [r for r in plan.initial_conditions if isinstance(r, RecordPresent)]
    if ids.keys() != {r.role for r in roles}:
        raise ValueError(
            f"record_bindings must have exactly these role keys: {sorted(r.role for r in roles)}"
        )
    facts = {}
    for role in roles:
        row = next(
            (r for r in rows.get(role.entity, []) if r["id"] == ids[role.role]), None
        )
        if row is None:
            raise ValueError(
                f"Binding for {role.role} must identify a row of {role.entity}"
            )
        if any(
            row.get(name) != ids[target] for name, target in role.references.items()
        ):
            raise ValueError(
                f"Choose related records for the references on {role.role}"
            )
        facts[role.role] = row
    return facts


def add_case_messages(
    request: CaseRequest,
    population: WorldBackground,
    additions: list[NewMessage],
    apps: set[str],
) -> dict[str, HistoricalEvent]:
    threads = {(e.app, e.thread_id) for e in population.events}
    slack_channels = {
        e.thread_id: e.channel for e in population.events if e.app == "slack"
    }
    added: dict[str, HistoricalEvent] = {}
    keys = {m.key for m in additions}
    existing = {e.id for e in population.events} | {
        e.thread_id for e in population.events
    }
    if len(keys) != len(additions) or keys & existing:
        raise ValueError(
            "New message keys must be unique and distinct from existing message and thread IDs"
        )
    customers = {p.email.casefold(): p.id for p in population.customers}
    employees = {p.email.casefold(): p.id for p in population.employees}
    for message in additions:
        if message.app not in apps:
            raise ValueError(
                f"App {message.app!r} is unavailable for case correspondence"
            )
        thread = message.thread_id
        if thread in added:
            thread = added[thread].thread_id
        if thread and (message.app, thread) not in threads:
            raise ValueError(
                "A reply must name an existing thread ID or an earlier message key of the same app"
            )
        at = message.at.astimezone(UTC)
        if (
            not population.as_of - timedelta(days=request.historical_days)
            <= at
            <= population.as_of
        ):
            raise ValueError("Case message timestamp is outside the history window")
        sender, recipient = message.sender.casefold(), message.recipient.casefold()
        event_id = stable_id(request.seed, f"message/{message.key}")
        event = HistoricalEvent(
            id=event_id,
            at=at,
            app=message.app,
            customer_id=customers.get(sender) or customers.get(recipient),
            employee_id=employees.get(sender) or employees.get(recipient),
            sender=message.sender,
            recipient=message.recipient,
            thread_id=thread or stable_id(event_id, "thread"),
            channel=message.channel
            or (slack_channels.get(thread) if message.app == "slack" else None),
            subject=message.subject,
            text=message.text,
        )
        population.events.append(event)
        threads.add((event.app, event.thread_id))
        if event.app == "slack":
            slack_channels[event.thread_id] = event.channel
        added[message.key] = event
    return added


def _check_response(effect: ResponseSent, facts: dict[str, JsonObject]) -> None:
    def read(source: ValueSource) -> JsonValue:
        return facts[source.role].get(source.field)

    expected = value_for(effect, read)
    if effect.calculation:
        operands = (effect.value_from, effect.calculation.operand)
        if any(Decimal(expected) == Decimal(str(read(source))) for source in operands):
            raise ValueError(
                "Choose operands so copying a single input gives an incorrect answer"
            )
    TypeAdapter(ParticipantEmail).validate_python(read(effect.recipient))


class CasePopulation(ContractModel):
    record_bindings: dict[str, NonBlankText]
    new_records: list[NewRecord] = Field(default_factory=list)
    new_messages: list[NewMessage] = Field(default_factory=list)
    search: SearchClues | None = None
    _case: PopulatedCase = PrivateAttr()

    @property
    def case(self) -> PopulatedCase:
        return self._case

    @model_validator(mode="after")
    def populate(self, info: ValidationInfo) -> Self:
        request: CaseRequest = info.context
        plan = request.plan
        population = request.background.model_copy(deep=True)
        keys = add_case_records(request, population.domain_rows, self.new_records)
        ids = {role: keys.get(key, key) for role, key in self.record_bindings.items()}
        facts = bind_case_records(plan, population.domain_rows, ids)
        check_initial_state(plan.initial_state_checks, facts, population.as_of)
        search = None
        signals = {}
        effect = plan.writes[0]
        if plan.behavior_kind == "search":
            if self.search is None:
                raise ValueError(
                    "Supply public search clues for the sender and subject"
                )
            evidence = next(
                r for r in plan.initial_conditions if isinstance(r, EvidencePresent)
            )
            subject_email = facts[evidence.subject_role].get("email")
            if (
                not isinstance(subject_email, str)
                or self.search.sender.casefold() != subject_email.casefold()
            ):
                raise ValueError(
                    "Select a subject record whose email identifies the sender"
                )
            add_case_messages(request, population, self.new_messages, {"gmail"})
            gmail = [e for e in population.events if e.app == "gmail"]
            search = self.search.resolve(
                [Candidate(e.id, e.thread_id, e.sender, e.subject, e.at) for e in gmail]
            )
            selected = next(e for e in gmail if e.id == search.latest.id)
            ids[evidence.role] = selected.id
            signals[evidence.role] = {
                "sender": selected.sender,
                "content": selected.text,
            }
            private_ids = {
                r["id"] for group in population.domain_rows.values() for r in group
            }
            private_ids.update(e.id for e in population.events)
            private_ids.update(e.thread_id for e in population.events if e.thread_id)
            public = f"{plan.instruction_template} {self.search.sender} {self.search.subject_contains} {effect.reply_text}".casefold()
            if any(locator.casefold() in public for locator in private_ids):
                raise ValueError(
                    "Keep private record, message and thread IDs out of the public clues"
                )
        else:
            if self.search is not None or self.new_messages:
                raise ValueError(
                    "Lookup and calculation use business rows without case-specific messages"
                )
            _check_response(effect, facts)
        self._case = PopulatedCase(population, ids, facts, signals, search)
        return self
