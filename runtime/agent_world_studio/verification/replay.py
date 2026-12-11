"""Replay private reference and negative trajectories through task-scoped tools."""

import json
from collections.abc import Callable

from pydantic import JsonValue

from ..app_providers.contracts import ToolFailure
from ..artifacts import digest_json
from ..chronology import check_chronology, validate_rules
from ..initial_state import check_seeded_initial_state
from ..models import JsonObject
from ..runtime.session import WorldSession
from ..runtime.world import WorldDefinition
from ..scenarios import (
    InfeasibleScenario,
    ReplayResult,
    ScenarioArtifacts,
    ScenarioValidationReport,
    ToolCall,
    EmailSent,
    SlackMessageAdded,
    FieldEquals,
    NewRecord,
    PreserveUnrelated,
    OrderedValues,
    RecordCount,
    RecordExists,
    RecordReference,
)
from .predicates import evaluate_invariant
from .scoring import verify
from .judge import RubricDecision, RubricInput, RubricJudge
from .trajectory import resolve_arguments


def _call_public(session: WorldSession, action: ToolCall) -> JsonValue:
    result = session.execute(action.tool_id, action.arguments)
    if isinstance(result, ToolFailure):
        raise InfeasibleScenario(
            f"{action.tool_id}: {result.error.code}: {result.error.message}"
        )
    return result.payload


def call(session: WorldSession, action: ToolCall) -> JsonObject:
    payload = _call_public(session, action)
    if not isinstance(payload, dict):
        raise InfeasibleScenario(f"Expected object result from {action.tool_id}")
    return payload


def _saved_control_judge(artifacts: ScenarioArtifacts) -> RubricJudge:
    decisions = {
        check.observed: RubricDecision(passed=check.passed, reason=check.evidence)
        for replay in artifacts.validation_report.replays
        for check in replay.assertions
        if check.id == "answer_rubric" and isinstance(check.observed, str)
    }

    def grade(item: RubricInput) -> RubricDecision:
        key = digest_json(item.model_dump(mode="json"))
        if key not in decisions:
            raise InfeasibleScenario(
                "No saved rubric decision for these exact control inputs"
            )
        return decisions[key]

    return grade


type ReceiptObserver = Callable[[str, JsonObject, JsonValue], None]


def _play_general_actions(
    session: WorldSession,
    artifacts: ScenarioArtifacts,
    actions: list[ToolCall],
    *,
    reference: bool,
    observe_reference: ReceiptObserver | None,
) -> None:
    results: list[JsonValue] = []
    known = artifacts.task.instruction
    private_ids = set(artifacts.references.get("private_ids", []))
    private_ids.update(
        row["id"] for table in artifacts.domain_rows.values() for row in table
    )
    for step, action in enumerate(actions):
        try:
            args = resolve_arguments(action.arguments, results)
        except ValueError as error:
            raise InfeasibleScenario(str(error)) from error
        if reference:
            encoded = json.dumps(args, ensure_ascii=False)
            for key in private_ids:
                if key in encoded and key not in known:
                    raise InfeasibleScenario(
                        f"Reference used a private ID before discovering it: "
                        f"{key!r} at call {step} ({action.tool_id})"
                    )
        result = _call_public(session, ToolCall(tool_id=action.tool_id, arguments=args))
        results.append(result)
        if reference:
            known += "\n" + json.dumps(result, ensure_ascii=False)
            if observe_reference is not None:
                observe_reference(action.tool_id, args, result)


def validate_replays(
    world: WorldDefinition,
    artifacts: ScenarioArtifacts,
    *,
    judge: RubricJudge | None = None,
    observe_reference: ReceiptObserver | None = None,
) -> ScenarioValidationReport:
    solution = artifacts.reference_solution
    cases = [
        ("reference", solution.actions, 1),
        ("no_op", [], 0),
        ("wrong_outcome", solution.wrong_actions, 0),
    ]
    general = artifacts.verifier.general
    if solution.side_effect_actions:
        cases.append(("unrelated_mutation", solution.side_effect_actions, 0))
    elif general is None:
        raise InfeasibleScenario("Missing unrelated mutation control")
    if general is not None:
        if solution.search_alternatives:
            raise InfeasibleScenario("Thread-search controls require a search verifier")
        used = {a.tool_id for a in solution.actions}
        if missing := set(artifacts.task.required_tool_ids) - used:
            raise InfeasibleScenario(
                f"Reference must demonstrate required tools: {sorted(missing)}"
            )
        if (
            general.rubric
            and judge is None
            and artifacts.validation_report.status == "passed"
        ):
            judge = _saved_control_judge(artifacts)
    if alternatives := solution.search_alternatives:
        cases.extend(
            [
                ("older_thread", [alternatives.older_thread], 0),
                ("other_topic", [alternatives.other_topic], 0),
            ]
        )
    replays = []
    baseline = None
    chronology = []
    validate_rules(artifacts.scenario.chronology, world.domain)
    for name, actions, expected in cases:
        with world.open_session(
            domain_seed=artifacts.domain_rows,
            provider_seed=artifacts.provider_seed,
            allowed_tool_ids=artifacts.task.allowed_tool_ids,
        ) as session:
            initial = session.state()
            if baseline is None:
                baseline = initial
                check_seeded_initial_state(
                    artifacts, world.domain, initial["domain"], initial["provider"]
                )
                chronology = check_chronology(
                    artifacts.scenario.chronology,
                    artifacts.scenario.clock,
                    initial["domain"],
                    artifacts.verifier.provider,
                    initial["provider"],
                )
                for assertion in artifacts.verifier.assertions:
                    if isinstance(
                        assertion,
                        (RecordCount, RecordExists, RecordReference, OrderedValues),
                    ):
                        checked = evaluate_invariant(assertion, initial)
                        if not checked.passed:
                            raise InfeasibleScenario(
                                f"Initial condition failed: {checked.model_dump_json()}"
                            )
            elif initial != baseline:
                raise InfeasibleScenario(
                    "Independent sessions opened with different observable state"
                )
            if general is not None:
                _play_general_actions(
                    session,
                    artifacts,
                    actions,
                    reference=name == "reference",
                    observe_reference=observe_reference,
                )
                answers = {
                    "reference": solution.final_answer,
                    "unrelated_mutation": solution.final_answer,
                    "wrong_outcome": solution.wrong_answer,
                }
                final_answer = answers.get(name, "")
            else:
                for action in actions:
                    call(session, action)
                final_answer = ""
            score = verify(
                scenario=artifacts,
                initial=initial,
                final=session.state(),
                final_answer=final_answer,
                trace=session.trace if general else None,
                judge=judge,
            )
            if score.score != expected:
                raise InfeasibleScenario(
                    f"{name} scored {score.score}, expected {expected}: {score.assertions}"
                )
            outcomes = {r.id: r.passed for r in score.assertions}
            target_ids = [
                a.id
                for a in artifacts.verifier.assertions
                if isinstance(a, (EmailSent, SlackMessageAdded, NewRecord))
                or isinstance(a, FieldEquals)
                and a.require_change
            ]
            if general is not None:
                preserved = "unrelated_state"
                target_ids = [i for i in general.assertion_ids if i != preserved]
            else:
                preserved = next(
                    a.id
                    for a in artifacts.verifier.assertions
                    if isinstance(a, PreserveUnrelated)
                )
            if name in (
                "no_op",
                "wrong_outcome",
                "older_thread",
                "other_topic",
            ) and all(outcomes[k] for k in target_ids):
                raise InfeasibleScenario(
                    f"{name} unexpectedly satisfied the task outcome"
                )
            if name == "unrelated_mutation" and (
                outcomes[preserved] or not all(outcomes[k] for k in target_ids)
            ):
                raise InfeasibleScenario(
                    "Side-effect replay must satisfy the target and violate preservation"
                )
            replays.append(ReplayResult(case=name, **score.model_dump()))
            if name == "reference":
                session.reset()
                if session.state() != initial:
                    raise InfeasibleScenario("Reset did not restore the initial state")
    return ScenarioValidationReport(
        status="passed",
        replays=replays,
        chronology=chronology,
        evidence=[
            "Reference and negative controls replayed in independent sessions. Reset restored the starting state."
        ],
    )
