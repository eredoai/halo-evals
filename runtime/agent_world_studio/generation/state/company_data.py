"""Author and validate the reusable business database and communication history."""

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import AwareDatetime, PrivateAttr, ValidationInfo, model_validator

from ...models import ContractModel, DomainModel, JsonObject, NonBlankText, ScaleSpec
from ...runtime.domain_store import DomainRows, create_domain_store
from ...runtime.seeds import stable_id
from ...scenarios import (
    BackgroundPerson,
    HistoricalEvent,
    ParticipantEmail,
    SlackChannelName,
    WorldBackground,
)


@dataclass(frozen=True)
class CompanyDataRequest:
    revision: str
    domain: DomainModel
    scale: ScaleSpec
    apps: set[str]
    start: datetime
    as_of: datetime

    def validate_saved(self, saved: WorldBackground) -> WorldBackground:
        if (
            saved.world_revision != self.revision
            or saved.as_of != self.as_of
            or len(saved.customers) != (self.scale.customers or 0)
            or len(saved.employees) != (self.scale.employees or 0)
            or len(saved.events) != (self.scale.events or 0)
            or saved.domain_rows.keys() != self.domain.entities.keys()
            or any(
                event.app not in self.apps or not event.sender or event.at < self.start
                for event in saved.events
            )
        ):
            raise ValueError(
                "Saved company data does not match its world, history window or population"
            )
        for table, entity in self.domain.entities.items():
            group = entity.population_role or table
            if (
                group not in {"customers", "employees"}
                or getattr(self.scale, group) is None
            ):
                continue
            roster = {p.id: p for p in getattr(saved, group)}
            if {row["id"] for row in saved.domain_rows[table]} != roster.keys():
                raise ValueError(
                    f"Saved {table} rows differ from the {group} population"
                )
            for row in saved.domain_rows[table]:
                person = roster[row["id"]]
                for key in ("email", "name", "first_name", "last_name"):
                    spec = entity.fields.get(key)
                    if (
                        spec
                        and spec.type == "string"
                        and row.get(key) != getattr(person, key)
                    ):
                        raise ValueError(
                            f"Saved {table}.{key} differs from its population identity"
                        )
        try:
            create_domain_store(self.domain, saved.domain_rows).close()
        except sqlite3.IntegrityError as error:
            raise ValueError(f"Invalid company database: {error}") from error
        return saved


class PersonDraft(ContractModel):
    key: NonBlankText
    first_name: NonBlankText
    last_name: NonBlankText
    email: ParticipantEmail


class CommunicationDraft(ContractModel):
    app: Literal["gmail", "slack"]
    at: AwareDatetime
    sender: ParticipantEmail
    recipient: ParticipantEmail
    thread: NonBlankText
    channel: SlackChannelName | None = None
    subject: NonBlankText
    text: NonBlankText


class CompanyData(ContractModel):
    customers: list[PersonDraft]
    employees: list[PersonDraft]
    records: dict[str, dict[NonBlankText, JsonObject]]
    events: list[CommunicationDraft]
    _background: WorldBackground = PrivateAttr()

    @model_validator(mode="after")
    def materialize(self, info: ValidationInfo) -> Self:
        request: CompanyDataRequest = info.context
        people: dict[str, dict[str, BackgroundPerson]] = {}
        emails = {"dispatch@example.test"}
        for group in ("customers", "employees"):
            drafts = getattr(self, group)
            count = getattr(request.scale, group) or 0
            if len(drafts) != count:
                raise ValueError(f"Supply exactly {count} {group}")
            people[group] = {}
            for draft in drafts:
                if draft.key in people[group] or draft.email.casefold() in emails:
                    raise ValueError(f"Duplicate person key or mailbox: {draft.key}")
                emails.add(draft.email.casefold())
                native_id = stable_id(
                    request.revision, f"population/{group}/{draft.key}"
                )
                people[group][draft.key] = BackgroundPerson(
                    id=("U" if group == "employees" else "C") + native_id,
                    first_name=draft.first_name,
                    last_name=draft.last_name,
                    email=draft.email,
                )

        rows = self._rows(request, people)
        events = self._events(request, people)
        background = WorldBackground(
            format_version=2,
            world_revision=request.revision,
            as_of=request.as_of,
            customers=list(people["customers"].values()),
            employees=list(people["employees"].values()),
            events=events,
            domain_rows=rows,
        )
        self._background = request.validate_saved(background)
        return self

    @property
    def background(self) -> WorldBackground:
        return self._background

    def _rows(
        self,
        request: CompanyDataRequest,
        people: Mapping[str, dict[str, BackgroundPerson]],
    ) -> DomainRows:
        entities = request.domain.entities
        if self.records.keys() != entities.keys():
            raise ValueError(f"Supply record tables for exactly {sorted(entities)}")

        ids: dict[str, dict[str, str]] = {}
        roster_by_table = {}
        for table, entity in entities.items():
            group = entity.population_role or table
            records = self.records[table]
            if group in people and getattr(request.scale, group) is not None:
                roster = people[group]
                if records.keys() != roster.keys():
                    raise ValueError(
                        f"Row keys for {table} must match all {group} keys"
                    )
                ids[table] = {key: p.id for key, p in roster.items()}
                roster_by_table[table] = roster
            else:
                if not records:
                    raise ValueError(f"Supply business data for {table}")
                ids[table] = {
                    key: stable_id(request.revision, f"record/{table}/{key}")
                    for key in records
                }

        rows: DomainRows = {}
        for table, records in self.records.items():
            rows[table] = []
            entity = entities[table]
            for key, authored in records.items():
                row = dict(authored)
                if "id" in row:
                    raise ValueError(f"Omit the generated id from {table}.{key}")
                if person := roster_by_table.get(table, {}).get(key):
                    for field in ("email", "first_name", "last_name", "name"):
                        spec = entity.fields.get(field)
                        if spec is None or spec.type != "string":
                            continue
                        value = getattr(person, field)
                        if field in row and row[field] != value:
                            raise ValueError(
                                f"Conflicting person identity on {table}.{key}.{field}"
                            )
                        row[field] = value
                for name, spec in entity.fields.items():
                    if spec.type == "reference" and (ref := row.get(name)) is not None:
                        if not isinstance(ref, str) or ref not in ids[spec.target]:
                            raise ValueError(
                                f"Unknown {spec.target} row key for {table}.{key}.{name}: {ref!r}"
                            )
                        row[name] = ids[spec.target][ref]
                rows[table].append({"id": ids[table][key], **row})
        return rows

    def _events(
        self,
        request: CompanyDataRequest,
        people: Mapping[str, dict[str, BackgroundPerson]],
    ) -> list[HistoricalEvent]:
        count = request.scale.events or 0
        if len(self.events) != count:
            raise ValueError(f"Supply exactly {count} shared communications")
        customers = {p.email: p.id for p in people["customers"].values()}
        employees = {p.email: p.id for p in people["employees"].values()}
        events = []
        named_channels = {
            event.thread: event.channel
            for event in self.events
            if event.app == "slack" and event.channel
        }
        for index, draft in enumerate(self.events):
            at = draft.at.astimezone(UTC)
            if (
                draft.app not in request.apps
                or not request.start <= at <= request.as_of
            ):
                raise ValueError(
                    f"Communication {index} has an unavailable app or out-of-window time"
                )
            parties = (draft.sender, draft.recipient)
            events.append(
                HistoricalEvent(
                    id=stable_id(request.revision, f"communication/{index}"),
                    at=at,
                    app=draft.app,
                    customer_id=next(
                        (customers[p] for p in parties if p in customers), None
                    ),
                    employee_id=next(
                        (employees[p] for p in parties if p in employees), None
                    ),
                    sender=draft.sender,
                    recipient=draft.recipient,
                    thread_id=stable_id(
                        request.revision, f"{draft.app}/thread/{draft.thread}"
                    ),
                    channel=draft.channel
                    or (
                        named_channels.get(draft.thread)
                        if draft.app == "slack"
                        else None
                    ),
                    subject=draft.subject,
                    text=draft.text,
                )
            )
        return sorted(events, key=lambda e: e.at)
