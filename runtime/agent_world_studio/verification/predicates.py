"""Trusted predicates for relationships and ordering in the business store."""

from datetime import datetime
from pydantic import JsonValue

from ..models import JsonObject
from ..runtime.session import WorldState
from ..scenarios import (
    AssertionResult,
    FieldLocator,
    OrderedValues,
    RecordCount,
    RecordExists,
    RecordLocator,
    RecordReference,
)


def record(state: WorldState, locator: RecordLocator) -> JsonObject | None:
    return next(
        (
            row
            for row in state["domain"][locator.entity]
            if row["id"] == locator.record_id
        ),
        None,
    )


def _value(state: WorldState, locator: FieldLocator) -> JsonValue:
    row = record(state, locator)
    return row[locator.field] if row is not None else None


def evaluate_invariant(
    check: RecordCount | RecordExists | RecordReference | OrderedValues,
    state: WorldState,
) -> AssertionResult:
    if isinstance(check, RecordCount):
        expected, observed = check.expected, len(state["domain"][check.entity])
        evidence = f"Record count in {check.entity}"
        passed = expected == observed
    elif isinstance(check, RecordExists):
        expected, observed = True, record(state, check) is not None
        evidence = f"Presence of {check.entity} record {check.record_id}"
        passed = expected == observed
    elif isinstance(check, RecordReference):
        expected = {"value": check.target.record_id, "target_exists": True}
        observed = {
            "value": _value(state, check),
            "target_exists": record(state, check.target) is not None,
        }
        evidence = f"Reference at {check.entity}.{check.field} on {check.record_id}"
        passed = expected == observed
    else:
        earlier, later = _value(state, check.earlier), _value(state, check.later)
        expected, observed = "earlier < later", {"earlier": earlier, "later": later}
        evidence = (
            f"{check.comparison} order of {check.earlier.field} and {check.later.field}"
        )
        if check.comparison == "numeric":
            passed = (
                type(earlier) in (int, float)
                and type(later) in (int, float)
                and earlier < later
            )
        elif isinstance(earlier, str) and isinstance(later, str):
            try:
                a, b = datetime.fromisoformat(earlier), datetime.fromisoformat(later)
            except ValueError:
                passed = False
            else:
                passed = (a.tzinfo is None) == (b.tzinfo is None) and a < b
        else:
            passed = False
    return AssertionResult(
        id=check.id,
        passed=passed,
        evidence=evidence,
        expected=expected,
        observed=observed,
    )
