"""Validate explicitly authored business dates against the seeded UTC clock."""

from datetime import UTC, date, datetime, timedelta
from typing import Literal

from pydantic import ConfigDict, Field

from .models import (
    ContractModel,
    DomainModel,
    EntityName,
    FieldName,
    JsonObject,
    NonBlankText,
    Slug,
)
from .runtime.domain_store import DomainRows, valid_seed_value


class DateWhen(ContractModel):
    model_config = ConfigDict(strict=True)
    field: FieldName
    equals: str | int | bool


class ChronologyRule(ContractModel):
    id: Slug
    entity: EntityName
    when: DateWhen
    date_field: FieldName
    format: Literal["date", "datetime"] = Field(
        default="date", exclude_if=lambda value: value == "date"
    )
    relation: Literal["before_clock_date"]

    def applies_to(self, row: JsonObject) -> bool:
        value = row.get(self.when.field)
        return type(value) is type(self.when.equals) and value == self.when.equals


class ChronologyObservation(ContractModel):
    rule_id: Slug
    entity: EntityName
    record_id: NonBlankText
    date_field: FieldName
    observed_date: date
    clock_date: date


class ChronologyViolation(ValueError):
    """The saved business rows violate an authored initial-state rule."""


def validate_rules(rules: list[ChronologyRule], domain: DomainModel) -> None:
    if len({r.id for r in rules}) != len(rules):
        raise ValueError("Chronology rule IDs must be unique")
    for rule in rules:
        entity = domain.entities.get(rule.entity)
        dates = entity.fields.get(rule.date_field) if entity else None
        field = entity.fields.get(rule.when.field) if entity else None
        if dates is None or dates.type != "string":
            raise ValueError(
                f"Chronology rule {rule.id!r} requires a declared ISO date string at {rule.entity}.{rule.date_field}"
            )
        if (
            field is None
            or field.type not in {"string", "enum", "integer", "boolean"}
            or not valid_seed_value(field, rule.when.equals)
        ):
            raise ValueError(
                f"Chronology rule {rule.id!r} has an invalid condition on {rule.entity}.{rule.when.field}"
            )


def native_clock(provider: str, seed: JsonObject) -> datetime | None:
    if provider != "automationbench":
        return None
    meta = seed.get("meta")
    if not isinstance(meta, dict) or "current_time" not in meta:
        return None
    native = meta["current_time"]
    message = "AutomationBench meta.current_time must be an ISO timestamp with timezone"
    if not isinstance(native, str):
        raise ChronologyViolation(message)
    try:
        moment = datetime.fromisoformat(native)
    except ValueError as error:
        raise ChronologyViolation(message) from error
    if moment.utcoffset() is None:
        raise ChronologyViolation(message)
    return moment.astimezone(UTC)


def calendar_date(value: str, date_format: Literal["date", "datetime"]) -> date:
    if date_format == "datetime":
        moment = datetime.fromisoformat(value)
        if moment.utcoffset() is None:
            raise ValueError("Timestamp needs a timezone offset")
        return moment.astimezone(UTC).date()
    observed = date.fromisoformat(value)
    if observed.isoformat() != value:
        raise ValueError("Expected an ISO YYYY-MM-DD date")
    return observed


def check_chronology(
    rules: list[ChronologyRule],
    clock: datetime | None,
    rows: DomainRows,
    provider: str,
    provider_seed: JsonObject,
) -> list[ChronologyObservation]:
    if not rules:
        return []
    if clock is None or clock.utcoffset() != timedelta(0):
        raise ChronologyViolation("Chronology requires a saved UTC scenario clock")
    native = native_clock(provider, provider_seed)
    if native is not None and native != clock:
        raise ChronologyViolation(
            "Scenario clock disagrees with AutomationBench meta.current_time"
        )
    today = clock.date()
    observations = []
    for rule in rules:
        representation = (
            "an ISO date"
            if rule.format == "date"
            else "a timezone-aware ISO timestamp with a UTC date"
        )
        for row in sorted(rows.get(rule.entity, []), key=lambda record: record["id"]):
            if not rule.applies_to(row):
                continue
            value = row.get(rule.date_field)
            description = f"Chronology rule {rule.id!r}: {rule.entity}[{row['id']}].{rule.date_field} = {value!r}; expected {representation} before {today.isoformat()} UTC"
            if not isinstance(value, str):
                raise ChronologyViolation(description)
            try:
                observed = calendar_date(value, rule.format)
            except (ValueError, OverflowError) as error:
                raise ChronologyViolation(description) from error
            if observed >= today:
                raise ChronologyViolation(description)
            observations.append(
                ChronologyObservation(
                    rule_id=rule.id,
                    entity=rule.entity,
                    record_id=row["id"],
                    date_field=rule.date_field,
                    observed_date=observed,
                    clock_date=today,
                )
            )
    return observations
