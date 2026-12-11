"""Bind typed outcome intents to actual seeded facts and private score assertions."""

from collections.abc import Callable
from decimal import Decimal, localcontext

from pydantic import JsonValue

from ...models import JsonObject, PolicySpec
from ...runtime.domain_store import DomainRows
from ...scenarios import (
    EmailSent,
    SlackMessageAdded,
    FieldEquals,
    NewRecord,
    InfeasibleScenario,
    PreserveUnrelated,
    OrderedValues,
    RealizedBranch,
    RecordCount,
    RecordExists,
    RecordLocator,
    RecordReference,
    VerifierSpec,
)
from ...task_plans import (
    FieldChanged,
    RecordCreated,
    ResponseSent,
    SlackPosted,
    ValueSource,
    WriteIntent,
)
from ...verification.email import email_body_matches


def value_for(effect: WriteIntent, read: Callable[[ValueSource], JsonValue]) -> str:
    if isinstance(effect, ResponseSent) and effect.reply_text is not None:
        return effect.reply_text
    source = effect.value_from
    if effect.condition is not None:
        branch = RealizedBranch.from_effect(effect, read(effect.condition.source))
        source = branch.selected_source
    return _value_from(effect, source, read)


def _value_from(
    effect: WriteIntent,
    source: ValueSource,
    read: Callable[[ValueSource], JsonValue],
) -> str:
    value = read(source)
    if calc := effect.calculation:
        other = read(calc.operand)
        if type(value) not in (int, float) or type(other) not in (int, float):
            raise InfeasibleScenario("Arithmetic requires two populated numeric fields")
        left, right = Decimal(str(value)), Decimal(str(other))
        if not left.is_finite() or not right.is_finite():
            raise InfeasibleScenario("Arithmetic requires finite numbers")
        with localcontext() as context:
            # The input may combine a very small quantity with a large integer.
            context.prec = max(
                len(left.as_tuple().digits) + len(right.as_tuple().digits),
                max(left.adjusted(), right.adjusted())
                - min(left.as_tuple().exponent, right.as_tuple().exponent)
                + 2,
            )
            match calc.operation:
                case "add":
                    result = left + right
                case "subtract":
                    result = left - right
                case "multiply":
                    result = left * right
        return _decimal_text(result)
    if isinstance(effect, ResponseSent) and type(value) in (int, float):
        return _decimal_text(Decimal(str(value)))
    if not isinstance(value, str) or not value.strip():
        raise InfeasibleScenario(
            f"{source.role}.{source.field} is not usable message or field content"
        )
    return value


def _decimal_text(value: Decimal) -> str:
    if not value:
        return "0"
    rendered = format(value, "f")
    return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered


def compile_verifier(
    effect: WriteIntent,
    *,
    provider: str,
    entities: dict[str, str],
    ids: dict[str, str],
    facts: dict[str, JsonObject],
    rows: DomainRows,
    references: dict[str, dict[str, str]],
    policies: list[PolicySpec],
    additional: tuple[WriteIntent, ...] = (),
    ordering: tuple[OrderedValues, ...] = (),
    thread_timestamps: dict[str, str] | None = None,
) -> VerifierSpec:
    def read(source: ValueSource) -> JsonValue:
        if source.field not in facts[source.role]:
            raise InfeasibleScenario(
                f"Missing seeded value at {source.role}.{source.field}"
            )
        return facts[source.role][source.field]

    def target_for(
        effect: WriteIntent,
    ) -> FieldEquals | EmailSent | SlackMessageAdded | NewRecord:
        if effect.condition is not None:
            left = _value_from(effect, effect.value_from, read)
            right = _value_from(effect, effect.condition.otherwise, read)
            mode = effect.body_match if isinstance(effect, ResponseSent) else "exact"
            if email_body_matches(left, right, mode) or email_body_matches(
                right, left, mode
            ):
                raise InfeasibleScenario(
                    "Conditional branches need distinct, observable text values"
                )
        expected = value_for(effect, read)
        if isinstance(effect, FieldChanged):
            if facts[effect.role].get(effect.field) == expected:
                raise InfeasibleScenario(
                    "Target field already contains the required value"
                )
            target = FieldEquals(
                id="target_field",
                entity=entities[effect.role],
                record_id=ids[effect.role],
                field=effect.field,
                expected=expected,
            )
        elif isinstance(effect, RecordCreated):
            return NewRecord(
                id="created_record",
                entity=effect.entity,
                values={
                    effect.field: expected,
                    **{
                        name: read(source)
                        for name, source in effect.fields_from.items()
                    },
                },
            )
        elif isinstance(effect, SlackPosted):
            channel = ids[effect.channel_role]
            return SlackMessageAdded(
                id="posted_slack",
                channel_id=channel,
                text=expected,
                parent_ts=thread_timestamps[channel] if effect.in_thread else None,
            )
        else:
            recipient = read(effect.recipient)
            if (
                not isinstance(recipient, str)
                or recipient.count("@") != 1
                or any(x in recipient for x in (",", ";", "\n", "\r", " "))
            ):
                raise InfeasibleScenario("Task recipient is not a single email address")
            target = EmailSent(
                id="sent_email",
                recipient=recipient,
                body=expected,
                body_match=effect.body_match,
                reply_to_message_id=ids[effect.reply_to_role]
                if effect.reply_to_role
                else None,
            )
        return target

    checks = []
    replies = []
    for index, step in enumerate((effect, *additional), start=1):
        target = target_for(step)
        if index > 1:
            target = target.model_copy(update={"id": f"{target.id}_{index}"})
        checks.append(target)
        if isinstance(target, EmailSent) and target.reply_to_message_id is not None:
            replies.append(target)
    checks.extend(ordering)
    for index, (role, entity) in enumerate(entities.items(), 1):
        checks.append(
            RecordExists(id=f"record_{index}", entity=entity, record_id=ids[role])
        )
        for n, (name, foreign_role) in enumerate(references[role].items(), 1):
            checks.append(
                RecordReference(
                    id=f"reference_{index}_{n}",
                    entity=entity,
                    record_id=ids[role],
                    field=name,
                    target=RecordLocator(
                        entity=entities[foreign_role], record_id=ids[foreign_role]
                    ),
                )
            )
    checks.extend(
        RecordCount(id=f"count_{entity}", entity=entity, expected=len(seeded))
        for entity, seeded in rows.items()
        if not any(
            isinstance(step, RecordCreated) and step.entity == entity
            for step in (effect, *additional)
        )
    )
    policy_assertions = {}
    for policy in policies:
        if policy.enforcement != "reply_in_original_thread" or len(replies) != 1:
            raise InfeasibleScenario(
                f"No original-thread assertion bound to policy {policy.id!r}"
            )
        policy_assertions[policy.id] = replies[0].id
    return VerifierSpec(
        provider=provider,
        assertions=[*checks, PreserveUnrelated(id="unrelated_state")],
        policy_assertions=policy_assertions,
    )
