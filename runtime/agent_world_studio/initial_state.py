"""Validate the business facts a task plan assumes at the start of a scenario."""

import operator
from datetime import datetime, timedelta

from .chronology import calendar_date, native_clock
from .models import DomainField, DomainModel, JsonObject, valid_seed_value
from .runtime.domain_store import DomainRows
from .scenarios import InfeasibleScenario, ScenarioArtifacts
from .task_plans import (
    InitialStateCheck,
    RecordPresent,
    Scalar,
    ScenarioDate,
    TaskPlan,
    ValueSource,
)


def validate_initial_state_checks(plan: TaskPlan, domain: DomainModel) -> None:
    roles = {
        r.role: domain.entities[r.entity]
        for r in plan.initial_conditions
        if isinstance(r, RecordPresent)
    }

    def field(source: ValueSource) -> DomainField:
        entity = roles.get(source.role)
        spec = entity.fields.get(source.field) if entity else None
        if spec is None or spec.type == "reference":
            raise ValueError(
                f"Initial state check needs a declared scalar field at {source.role}.{source.field}"
            )
        return spec

    numeric = {"integer", "number"}
    for check in plan.initial_state_checks:
        if check.when and not valid_seed_value(
            field(check.when.source), check.when.equals
        ):
            raise ValueError(f"Invalid initial state condition for {check.reason!r}")
        left = field(check.left)
        right = check.right
        if isinstance(right, ScenarioDate):
            compatible = left.type == "string"
        elif isinstance(right, ValueSource):
            other = field(right)
            types = {left.type, other.type}
            compatible = right != check.left and (
                types <= numeric
                or check.op == "eq"
                and (len(types) == 1 or types <= {"string", "enum"})
            )
        elif check.op == "eq":
            compatible = valid_seed_value(left, right)
        else:
            compatible = left.type in numeric and type(right) in (int, float)
        if not compatible:
            raise ValueError(
                f"Incompatible initial state comparison for {check.reason!r}: {check.model_dump_json()}"
            )


def check_initial_state(
    checks: list[InitialStateCheck],
    facts: dict[str, JsonObject],
    clock: datetime | None,
) -> None:
    def value(source: ValueSource) -> Scalar:
        observed = facts.get(source.role, {}).get(source.field)
        if observed is None or isinstance(observed, (dict, list)):
            raise InfeasibleScenario(
                f"Initial state check requires a value for {source.role}.{source.field}"
            )
        return observed

    comparisons = {
        "eq": operator.eq,
        "lt": operator.lt,
        "le": operator.le,
        "gt": operator.gt,
        "ge": operator.ge,
    }
    for check in checks:
        if check.when:
            source = check.when.source
            if facts[source.role].get(source.field) != check.when.equals:
                continue
        left = value(check.left)
        right = check.right
        if isinstance(right, ScenarioDate):
            if clock is None or clock.utcoffset() != timedelta(0):
                raise InfeasibleScenario(
                    "Initial state check requires a saved UTC scenario clock"
                )
            if not isinstance(left, str):
                raise InfeasibleScenario(
                    f"Expected an ISO {right.format} for {check.reason!r}"
                )
            try:
                left = calendar_date(left, right.format)
            except (ValueError, OverflowError) as error:
                raise InfeasibleScenario(
                    f"Expected an ISO {right.format} for {check.reason!r}: {error}"
                ) from error
            right = clock.date()
        elif isinstance(right, ValueSource):
            right = value(right)
        if not comparisons[check.op](left, right):
            raise InfeasibleScenario(
                f"Initial state check failed: {check.reason}. "
                f"Expected {check.left.role}.{check.left.field} {check.op} {right!r}, observed {left!r}"
            )


def bound_record(
    role: RecordPresent, references: JsonObject, rows: DomainRows
) -> JsonObject:
    roles = references.get("roles")
    bindings = references.get("records")
    record_id = roles.get(role.role) if isinstance(roles, dict) else None
    if (
        not isinstance(record_id, str)
        or not isinstance(bindings, dict)
        or bindings.get(role.role) != {"entity": role.entity, "id": record_id}
    ):
        raise InfeasibleScenario(f"Invalid record binding for role {role.role!r}")
    matches = [r for r in rows.get(role.entity, []) if r.get("id") == record_id]
    if len(matches) != 1:
        raise InfeasibleScenario(
            f"Expected one initial {role.entity} record for role {role.role!r}"
        )
    return matches[0]


def check_seeded_initial_state(
    item: ScenarioArtifacts,
    domain: DomainModel,
    rows: DomainRows,
    provider_seed: JsonObject,
) -> None:
    checks = item.plan.initial_state_checks
    if not checks:
        return
    if any(isinstance(check.right, ScenarioDate) for check in checks):
        native = native_clock(item.verifier.provider, provider_seed)
        if native is not None and native != item.scenario.clock:
            raise InfeasibleScenario("Scenario clock disagrees with the provider clock")
    facts = {}
    for role in item.plan.initial_conditions:
        if not isinstance(role, RecordPresent):
            continue
        row = bound_record(role, item.references, rows)
        for name, spec in domain.entities[role.entity].fields.items():
            if not valid_seed_value(spec, row.get(name)):
                raise InfeasibleScenario(
                    f"Invalid {spec.type} value for {role.role}.{name}"
                )
        facts[role.role] = row
    check_initial_state(checks, facts, item.scenario.clock)
