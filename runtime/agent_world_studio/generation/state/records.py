"""Materialize typed business rows and scenario facts from a fixed role graph."""

import re
from dataclasses import dataclass
from typing import Self
from random import Random

from pydantic import Field, PrivateAttr, ValidationInfo, model_validator

from ...models import ContractModel, DomainModel, EnumField, JsonObject, NonBlankText
from ...initial_state import check_initial_state
from ...runtime.domain_store import DomainRows, valid_seed_value
from ...runtime.seeds import scenario_time, stable_id
from ...scenarios import InfeasibleScenario
from ...task_plans import (
    WriteIntent,
    FieldChanged,
    RecordPresent,
    TaskPlan,
    ValueSource,
)
from .sampling import (
    SamplingGroup,
    sampled_rows,
    sampling_fields,
)


class BranchFacts(ContractModel):
    role: str
    field: str
    equals: str | int | bool
    matches: bool
    value_is_fixed: bool
    current_value: str | int | bool | None
    selected_source: ValueSource


def plan_branch(
    domain: DomainModel,
    entities: dict[str, str],
    effect: WriteIntent,
    variant: int,
    seed: str,
) -> BranchFacts | None:
    condition = effect.condition
    if condition is None:
        return None
    source = condition.source
    field = domain.entities[entities[source.role]].fields[source.field]
    positive = variant % 2 == 1
    fixed = True
    value = condition.equals
    if not positive:
        if isinstance(field, EnumField):
            alternatives = [v for v in field.values if v != condition.equals]
            if not alternatives:
                raise InfeasibleScenario("No alternate value for conditional enum")
            value = Random(stable_id(seed, "branch")).choice(alternatives)
        elif field.type == "boolean":
            value = not condition.equals
        elif field.type == "integer":
            value = (
                condition.equals + 1
                if condition.equals < 2**63 - 1
                else condition.equals - 1
            )
        else:
            # No enumerated alternate exists for free-form strings. The proposal chooses it.
            value = None
            fixed = False
    return BranchFacts(
        role=source.role,
        field=source.field,
        equals=condition.equals,
        matches=positive,
        value_is_fixed=fixed,
        current_value=value,
        selected_source=effect.value_from if positive else condition.otherwise,
    )


@dataclass
class Layout:
    entities: dict[str, str]
    references: dict[str, dict[str, str]]
    branch: BranchFacts | None = None


def layout_for(domain: DomainModel, plan: TaskPlan) -> Layout:
    records = [x for x in plan.initial_conditions if isinstance(x, RecordPresent)]
    entities = {x.role: x.entity for x in records}
    refs = {x.role: dict(x.references) for x in records}
    todo = list(entities)
    while todo:
        role = todo.pop()
        for name, field in domain.entities[entities[role]].fields.items():
            if field.type != "reference" or not field.required or name in refs[role]:
                continue
            target = next(
                (r for r, entity in entities.items() if entity == field.target), None
            )
            if target is None:
                target = f"_related_{field.target}"
                entities[target] = field.target
                refs[target] = {}
                todo.append(target)
            refs[role][name] = target
    return Layout(entities=entities, references=refs)


@dataclass(frozen=True)
class ContentRequest:
    domain: DomainModel
    layout: Layout
    evidence_roles: set[str]
    plan: TaskPlan
    seed: str
    variant: int
    historical_days: int = 1


@dataclass
class MaterializedContent:
    rows: DomainRows
    ids: dict[str, str]
    facts: dict[str, JsonObject]
    evidence: dict[str, str]


class ScenarioContent(ContractModel):
    records: dict[str, JsonObject]
    evidence: dict[str, NonBlankText]
    sampling: list[SamplingGroup] = Field(default_factory=list)
    _materialized: MaterializedContent = PrivateAttr()

    @model_validator(mode="after")
    def check_content(self, info: ValidationInfo) -> Self:
        request: ContentRequest = info.context
        domain, layout, evidence_roles = (
            request.domain,
            request.layout,
            request.evidence_roles,
        )
        if (
            set(self.records) != set(layout.entities)
            or set(self.evidence) != evidence_roles
        ):
            raise ValueError(
                f"Supply exactly record roles {sorted(layout.entities)} and evidence roles {sorted(evidence_roles)}"
            )
        sampled = sampling_fields(self.sampling, domain, layout.entities)
        branch = layout.branch
        if branch is not None and (branch.role, branch.field) not in sampled:
            actual = self.records[branch.role].get(branch.field)
            if branch.value_is_fixed and (
                type(actual) is not type(branch.current_value)
                or actual != branch.current_value
            ):
                raise ValueError(
                    f"Use the fixed branch fact {branch.role}.{branch.field} = {branch.current_value!r}"
                )
            if (
                type(actual) is type(branch.equals) and actual == branch.equals
            ) != branch.matches:
                raise ValueError(
                    f"Record must realize the requested branch at {branch.role}.{branch.field}"
                )
        if branch is not None:
            field = domain.entities[layout.entities[branch.role]].fields[branch.field]
            if isinstance(field, EnumField):
                binding = "{{" + branch.role + "." + branch.field + "}}"
                labels = "|".join(
                    re.escape(label)
                    for label in sorted(field.values, key=len, reverse=True)
                )
                raw_label = re.compile(
                    r"(?<!\w)(?:" + labels + r")(?!\w)", re.IGNORECASE
                )
                for role, template in self.evidence.items():
                    literal = re.sub(r"{{[^{}]*}}", "", template)
                    if raw_label.search(literal):
                        raise ValueError(
                            f"In {role} use {binding} for the current state. Avoid literal status labels and claims about an alternate state."
                        )
        for role, entity_name in layout.entities.items():
            fields = domain.entities[entity_name].fields
            row = self.records[role]
            unknown = set(row) - {
                name for name, field in fields.items() if field.type != "reference"
            }
            if unknown:
                raise ValueError(f"Unexpected fields on {role}: {sorted(unknown)}")
            for name, field in fields.items():
                if field.type == "reference":
                    continue
                if (role, name) in sampled:
                    if name in row:
                        raise ValueError(
                            f"Supply {role}.{name} in sampling only, not as a literal"
                        )
                    continue
                value = row.get(name)
                if field.type in {"number", "integer"} and (
                    field.required or value is not None
                ):
                    raise ValueError(
                        f"Declare a sampling range for numeric field {role}.{name}"
                    )
                if not valid_seed_value(field, value):
                    raise ValueError(f"Invalid {field.type} value for {role}.{name}")
        rows, ids, facts = business_rows(
            domain,
            request.plan,
            layout,
            self,
            request.seed,
            request.variant,
            request.historical_days,
        )
        for step in request.plan.writes:
            if calc := step.calculation:
                sources = [step.value_from, calc.operand]
                if step.condition:
                    sources.append(step.condition.otherwise)
                for source in sources:
                    if (source.role, source.field) not in sampled:
                        raise ValueError(
                            f"Declare a numeric sampling range for arithmetic input {source.role}.{source.field}"
                        )
        check_initial_state(
            request.plan.initial_state_checks,
            facts,
            scenario_time(request.seed, request.historical_days),
        )
        self._materialized = MaterializedContent(
            rows, ids, facts, bind_evidence(self.evidence, facts)
        )
        return self


def business_rows(
    domain: DomainModel,
    plan: TaskPlan,
    layout: Layout,
    content: ScenarioContent,
    seed: str,
    variant: int,
    historical_days: int = 1,
) -> tuple[DomainRows, dict[str, str], dict[str, JsonObject]]:
    ids = {role: stable_id(seed, role) for role in layout.entities}
    condition = next(
        (
            effect.condition
            for effect in plan.outcome_intents
            if isinstance(effect, WriteIntent) and effect.condition is not None
        ),
        None,
    )
    samples = sampled_rows(
        content.sampling,
        domain,
        layout.entities,
        seed,
        scenario_time(seed, historical_days),
        condition,
        variant % 2 == 1,
        pinned_value=layout.branch.current_value
        if layout.branch and layout.branch.value_is_fixed
        else None,
    )
    rows_by_role = {
        role: {
            "id": ids[role],
            **content.records[role],
            **samples[role],
            **{field: ids[target] for field, target in layout.references[role].items()},
        }
        for role in layout.entities
    }
    rows: DomainRows = {}
    for role, row in rows_by_role.items():
        rows.setdefault(layout.entities[role], []).append(row)
    if isinstance(first := plan.writes[0], FieldChanged):
        target = rows_by_role[first.role]
        rows[layout.entities[first.role]].append(
            {**target, "id": stable_id(seed, "_distractor")}
        )
    for effect in plan.writes:
        condition = getattr(effect, "condition", None)
        if condition is None:
            continue
        source = condition.source
        value = rows_by_role[source.role].get(source.field)
        if (type(value) is type(condition.equals) and value == condition.equals) != (
            variant % 2 == 1
        ):
            raise InfeasibleScenario(
                "Seeded business facts disagree with the selected variant branch"
            )
        if (
            layout.branch
            and layout.branch.value_is_fixed
            and value != layout.branch.current_value
        ):
            raise InfeasibleScenario(
                "Seeded value differs from the branch fact used to author the evidence"
            )
        rows_by_role[source.role].setdefault(source.field, None)
    return rows, ids, rows_by_role


def bind_evidence(
    templates: dict[str, str], records: dict[str, JsonObject]
) -> dict[str, str]:
    """Resolve declarative business facts after sampling; no template code executes."""

    def replacement(match: re.Match[str]) -> str:
        role, field = match.groups()
        value = records.get(role, {}).get(field)
        if value is None or isinstance(value, (dict, list)):
            raise InfeasibleScenario(
                f"Evidence refers to unavailable scalar {role}.{field}"
            )
        return str(value)

    messages = {}
    for role, template in templates.items():
        text = re.sub(
            r"{{\s*([a-z_][a-z0-9_]*)\.([a-z][a-z0-9_]*)\s*}}", replacement, template
        )
        if "{{" in text or "}}" in text:
            raise InfeasibleScenario(
                f"Malformed business-value binding in evidence role {role!r}"
            )
        messages[role] = text
    return messages
