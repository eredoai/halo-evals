"""Score declared outcomes against trusted snapshots of both stores."""

from copy import deepcopy

from ..artifacts import digest_json
from ..models import JsonObject
from ..runtime.session import WorldState
from ..scenarios import (
    AssertionResult,
    EmailSent,
    FieldEquals,
    NewRecord,
    SlackMessageAdded,
    PreserveUnrelated,
    OrderedValues,
    RecordCount,
    RecordExists,
    RecordReference,
    ScenarioArtifacts,
    VerificationResult,
    VerifierSpec,
)
from .predicates import evaluate_invariant, record
from .general import check_general
from .judge import RubricJudge
from .email import email_body_matches
from .slack import check_slack, slack_messages


def _mailbox(state: WorldState, provider: str) -> JsonObject:
    gmail = state["provider"]["gmail"]
    if provider == "automationbench":
        return gmail
    if provider == "env0":
        return gmail["users"]["default"]
    raise ValueError(f"No Gmail state inspector for {provider!r}")


def _field_equal(actual: object, expected: object) -> bool:
    if type(actual) in (int, float) and type(expected) in (int, float):
        return actual == expected
    return type(actual) is type(expected) and actual == expected


def _matches(message: JsonObject, assertion: EmailSent, provider: str) -> bool:
    if message.get("cc") or message.get("bcc"):
        return False
    if provider == "automationbench":
        return (
            "SENT" in message["label_ids"]
            and message["to"] == [assertion.recipient]
            and email_body_matches(
                message["body_plain"], assertion.body, assertion.body_match
            )
        )
    return (
        message["isSent"] is True
        and message["to"] == assertion.recipient
        and email_body_matches(message["body"], assertion.body, assertion.body_match)
    )


def verify(
    *,
    initial: WorldState,
    final: WorldState,
    scenario: ScenarioArtifacts | None = None,
    verifier: VerifierSpec | None = None,
    final_answer: str = "",
    trace: list[JsonObject] | None = None,
    judge: RubricJudge | None = None,
) -> VerificationResult:
    """Malformed inspection data is an infrastructure error and propagates to the caller."""
    if (scenario is None) == (verifier is None):
        raise TypeError("Specify exactly one of scenario or verifier")
    if scenario is not None:
        verifier = scenario.verifier
    assert verifier is not None
    if verifier.general is not None:
        return check_general(
            verifier.general,
            provider=verifier.provider,
            initial=initial,
            final=final,
            answer=final_answer,
            trace=trace or [],
            judge=judge,
            instruction=scenario.task.instruction if scenario else "",
            clock=scenario.scenario.clock if scenario else None,
        )
    remaining = deepcopy(final)
    results = {}
    for assertion in verifier.assertions:
        if isinstance(assertion, FieldEquals):
            old = record(initial, assertion)
            new = record(final, assertion)
            if old is None:
                raise ValueError(
                    f"Verifier target {assertion.record_id} missing from baseline"
                )
            if assertion.field not in old or (
                new is not None and assertion.field not in new
            ):
                raise ValueError(
                    f"Verifier field {assertion.entity}.{assertion.field} missing from snapshot"
                )
            expected = assertion.expected
            observed = new[assertion.field] if new is not None else None
            passed = (
                new is not None
                and (
                    not assertion.require_change
                    or not _field_equal(old[assertion.field], expected)
                )
                and _field_equal(observed, expected)
            )
            scoped = record(remaining, assertion)
            if scoped is not None:
                scoped[assertion.field] = old[assertion.field]
            evidence = f"{assertion.entity}.{assertion.field} on {assertion.record_id}"
        elif isinstance(assertion, NewRecord):
            baseline_ids = {row["id"] for row in initial["domain"][assertion.entity]}
            rows = remaining["domain"][assertion.entity]
            matches = [
                row
                for row in rows
                if row["id"] not in baseline_ids
                and assertion.values.keys() <= row.keys()
                and all(
                    _field_equal(value, assertion.values.get(key))
                    for key, value in row.items()
                    if key != "id" or "id" in assertion.values
                )
            ]
            passed = len(matches) == 1
            expected = assertion.values
            observed = [row["id"] for row in matches]
            evidence = f"{len(matches)} new {assertion.entity} records matched the requested fields."
            if passed:
                rows.remove(matches[0])
        elif isinstance(assertion, SlackMessageAdded):
            results[assertion.id] = check_slack(
                assertion,
                slack_messages(initial["provider"]["slack"], verifier.provider),
                slack_messages(remaining["provider"]["slack"], verifier.provider),
            )
            continue
        elif isinstance(assertion, EmailSent):
            before = _mailbox(initial, verifier.provider)
            after = _mailbox(remaining, verifier.provider)
            existing = {item["id"] for item in before["messages"]}
            thread_key = (
                "thread_id" if verifier.provider == "automationbench" else "threadId"
            )
            expected_thread = None
            if assertion.reply_to_message_id is not None:
                source = next(
                    (
                        m
                        for m in before["messages"]
                        if m["id"] == assertion.reply_to_message_id
                    ),
                    None,
                )
                if source is None:
                    raise ValueError(
                        f"Reply target {assertion.reply_to_message_id!r} missing from initial mailbox"
                    )
                expected_thread = source[thread_key]
            matches = [
                item
                for item in after["messages"]
                if item["id"] not in existing
                and _matches(item, assertion, verifier.provider)
                and (expected_thread is None or item[thread_key] == expected_thread)
            ]
            passed = len(matches) == 1
            expected = {
                "count": 1,
                "recipient": assertion.recipient,
                "body": assertion.body,
                "reply_thread": expected_thread,
            }
            observed = {
                "matching_message_ids": [m["id"] for m in matches],
                "new_message_ids": [
                    m["id"] for m in after["messages"] if m["id"] not in existing
                ],
            }
            if assertion.body_match == "standalone":
                expected["body_match"] = assertion.body_match
            evidence = f"{len(matches)} new sent messages match the required recipient and content."
            if matches:
                message = matches[0]
                after["messages"].remove(message)
                if verifier.provider == "env0":
                    # A new message can create its own thread and advances the native mailbox cursor.
                    old_threads = {thread["id"] for thread in before["threads"]}
                    if message["threadId"] not in old_threads:
                        after["threads"] = [
                            thread
                            for thread in after["threads"]
                            if thread["id"] != message["threadId"]
                        ]
                    after["user"]["historyId"] = before["user"]["historyId"]
        elif isinstance(
            assertion, (OrderedValues, RecordCount, RecordExists, RecordReference)
        ):
            results[assertion.id] = evaluate_invariant(assertion, final)
            continue
        else:
            continue
        results[assertion.id] = AssertionResult(
            id=assertion.id,
            passed=passed,
            evidence=evidence,
            expected=expected,
            observed=observed,
        )
    for assertion in verifier.assertions:
        if isinstance(assertion, PreserveUnrelated):
            expected_state = digest_json(initial)
            observed_state = digest_json(remaining)
            passed = expected_state == observed_state
            results[assertion.id] = AssertionResult(
                id=assertion.id,
                passed=passed,
                expected=expected_state,
                observed=observed_state,
                evidence="All unrelated state matches baseline."
                if passed
                else "Unrelated business or application state changed.",
            )
    ordered = [results[a.id] for a in verifier.assertions]
    return VerificationResult(
        score=int(all(a.passed for a in ordered)), assertions=ordered
    )
