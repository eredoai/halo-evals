"""Deterministic business values from explicit role and field declarations."""

from datetime import datetime, timedelta
from decimal import Decimal
from itertools import combinations
from random import Random
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from ...models import ContractModel, DomainModel, FieldName, JsonObject
from ...runtime.domain_store import valid_seed_value
from ...runtime.seeds import stable_id
from ...scenarios import FieldLocator, InfeasibleScenario, OrderedValues
from ...task_plans import FieldChanged, ValueCondition, WriteIntent


class BoundField(ContractModel):
    role: str
    field: FieldName


class DateBinding(BoundField):
    days_after_start: StrictInt = 0
    format: Literal["date", "datetime"] = "date"


class AmountBinding(BoundField):
    unit: Literal["major", "minor"]


class SampleRange(ContractModel):
    name: FieldName
    minimum: StrictInt
    maximum: StrictInt

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("Sampling minimum exceeds maximum")
        return self


class DateRange(SampleRange):
    """Range in whole days relative to the deterministic scenario clock."""

    type: Literal["date"]
    bindings: Annotated[list[DateBinding], Field(min_length=1)]


class AmountRange(SampleRange):
    """Inclusive range in integer minor units; e.g. 1950 cents is 19.50."""

    type: Literal["amount"]
    decimal_places: Annotated[int, Field(strict=True, ge=0, le=6)]
    bindings: Annotated[list[AmountBinding], Field(min_length=1)]


class IntegerRange(SampleRange):
    type: Literal["integer"]
    bindings: Annotated[list[BoundField], Field(min_length=1)]


SamplingGroup = Annotated[
    DateRange | AmountRange | IntegerRange, Field(discriminator="type")
]


def date_ordering(
    groups: list[SamplingGroup],
    entities: dict[str, str],
    ids: dict[str, str],
    effects: list[WriteIntent],
) -> list[OrderedValues]:
    changed = {
        (step.role, step.field) for step in effects if isinstance(step, FieldChanged)
    }
    checks = []
    for group in groups:
        if not isinstance(group, DateRange):
            continue
        bindings = sorted(
            (b for b in group.bindings if (b.role, b.field) not in changed),
            key=lambda b: b.days_after_start,
        )
        for a, b in combinations(bindings, 2):
            if a.days_after_start == b.days_after_start or a.format != b.format:
                continue
            checks.append(
                OrderedValues(
                    id=f"date_order_{len(checks) + 1}",
                    comparison="timestamp",
                    earlier=FieldLocator(
                        entity=entities[a.role], record_id=ids[a.role], field=a.field
                    ),
                    later=FieldLocator(
                        entity=entities[b.role], record_id=ids[b.role], field=b.field
                    ),
                )
            )
    return checks


def sampling_fields(
    groups: list[SamplingGroup], domain: DomainModel, roles: dict[str, str]
) -> set[tuple[str, str]]:
    if len({group.name for group in groups}) != len(groups):
        raise ValueError("Sampling group names must be unique")
    seen = set()
    for group in groups:
        for binding in group.bindings:
            entity = roles.get(binding.role)
            field = (
                domain.entities[entity].fields.get(binding.field) if entity else None
            )
            if field is None:
                raise ValueError(
                    f"Sampling refers to unknown field {binding.role}.{binding.field}"
                )
            key = (binding.role, binding.field)
            if key in seen:
                raise ValueError(
                    f"Multiple samplers for {binding.role}.{binding.field}"
                )
            if isinstance(group, DateRange):
                permitted = {"string"}
            elif (
                isinstance(group, AmountRange)
                and binding.unit == "major"
                and group.decimal_places
            ):
                permitted = {"number"}
            else:
                permitted = {"integer", "number"}
            if field.type not in permitted:
                raise ValueError(
                    f"{group.type} sampler is incompatible with {binding.role}.{binding.field} ({field.type})"
                )
            seen.add(key)
    return seen


def _sample(
    group: SamplingGroup,
    seed: str,
    anchor: datetime,
    condition: ValueCondition | None,
    positive: bool,
    pinned_value: str | int | bool | None,
) -> int:
    rng = Random(stable_id(seed, group.name))
    if condition:
        match = next(
            (
                b
                for b in group.bindings
                if (b.role, b.field) == (condition.source.role, condition.source.field)
            ),
            None,
        )
        if match is not None:
            desired = condition.equals if pinned_value is None else pinned_value
            if isinstance(match, DateBinding):
                try:
                    moment = datetime.fromisoformat(str(desired))
                    value = (
                        moment.date() - anchor.date()
                    ).days - match.days_after_start
                except ValueError:
                    value = None
            else:
                value = desired
            within = type(value) is int and group.minimum <= value <= group.maximum
            if positive or pinned_value is not None:
                if not within:
                    raise InfeasibleScenario(
                        f"Branch condition is outside sampling group {group.name!r}"
                    )
                return value
            if within:
                if group.minimum == group.maximum:
                    raise InfeasibleScenario(
                        f"Sampling group {group.name!r} cannot realize the other branch"
                    )
                candidate = rng.randint(group.minimum, group.maximum - 1)
                return candidate + 1 if candidate >= value else candidate
    return rng.randint(group.minimum, group.maximum)


def sampled_rows(
    groups: list[SamplingGroup],
    domain: DomainModel,
    roles: dict[str, str],
    seed: str,
    anchor: datetime,
    condition: ValueCondition | None = None,
    positive: bool = True,
    pinned_value: str | int | bool | None = None,
) -> dict[str, JsonObject]:
    rows = {role: {} for role in roles}
    for group in groups:
        sample = _sample(group, seed, anchor, condition, positive, pinned_value)
        for binding in group.bindings:
            if isinstance(group, DateRange):
                try:
                    moment = anchor + timedelta(days=sample + binding.days_after_start)
                except OverflowError as exc:
                    raise InfeasibleScenario(
                        f"Date sampling group {group.name!r} exceeds the supported calendar"
                    ) from exc
                value = (
                    moment.date().isoformat()
                    if binding.format == "date"
                    else moment.isoformat()
                )
            elif (
                isinstance(group, AmountRange)
                and binding.unit == "major"
                and group.decimal_places
            ):
                exact = Decimal(sample).scaleb(-group.decimal_places)
                value = float(exact)
                if Decimal(str(value)) != exact:
                    raise InfeasibleScenario(
                        f"Amount group {group.name!r} cannot preserve its declared decimal precision"
                    )
            else:
                value = sample
            if not valid_seed_value(
                domain.entities[roles[binding.role]].fields[binding.field], value
            ):
                raise InfeasibleScenario(
                    f"Sampled value for {binding.role}.{binding.field} exceeds its domain field type"
                )
            rows[binding.role][binding.field] = value
    return rows
