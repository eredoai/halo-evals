"""Populate an authored behavior and verify its solution through the scoped runtime."""

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Self

from pydantic import Field, JsonValue, PrivateAttr, ValidationInfo, model_validator

from ...artifacts import digest_json
from ...config import WorldConfig
from ...general_tasks import GeneralVerifier
from ...initial_state import check_initial_state
from ...llm.client import StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import (
    ContractModel,
    FieldName,
    JsonObject,
    NonBlankText,
    ProviderToolSpec,
)
from ...runtime.world import WorldDefinition
from ...scenarios import (
    BundleValidationReport,
    InfeasibleScenario,
    ReferenceSolution,
    ScenarioArtifacts,
    ScenarioSpec,
    ScenarioValidationReport,
    TaskSpec,
    VerifierSpec,
    WorldBackground,
)
from ...task_plans import RecordPresent, TaskFamilySpec, TaskPlan
from ...verification import validate_replays
from ...verification.judge import generator_judge
from ...verification.queries import QUERY_FUNCTIONS
from ..progress import StageProgress
from .applications import build_evidence
from .case_population import (
    CaseRequest,
    NewMessage,
    NewRecord,
    add_case_messages,
    add_case_records,
    bind_case_records,
)


@dataclass(frozen=True)
class GeneralPopulationRequest(CaseRequest):
    service_apps: dict[str, str]


@dataclass(frozen=True)
class GeneralState:
    background: WorldBackground
    references: JsonObject


def _resolve_message_records(
    messages: list[NewMessage], role_ids: dict[str, str], new_ids: dict[str, str]
) -> list[NewMessage]:
    def substitute(match: re.Match[str]) -> str:
        name = match[1]
        if name in role_ids and name in new_ids and role_ids[name] != new_ids[name]:
            raise ValueError(
                f"Ambiguous record placeholder {name!r}: a role and a new row use this name"
            )
        record_id = role_ids.get(name) or new_ids.get(name)
        if record_id is None:
            raise ValueError(
                f"Unknown record placeholder {name!r}: use a bound role or new row key"
            )
        return record_id

    def resolve(value: str) -> str:
        value = re.sub(r"\[\[record:([^\[\]\n]*)\]\]", substitute, value)
        if "[[record:" in value:
            raise ValueError("Use a complete [[record:name]] placeholder")
        return value

    return [
        message.model_copy(
            update={"subject": resolve(message.subject), "text": resolve(message.text)}
        )
        for message in messages
    ]


class GeneralPopulation(ContractModel):
    record_bindings: dict[FieldName, NonBlankText]
    evidence_bindings: dict[FieldName, NonBlankText] = Field(default_factory=dict)
    new_records: list[NewRecord] = Field(default_factory=list)
    new_messages: list[NewMessage] = Field(default_factory=list)
    _state: GeneralState = PrivateAttr()

    @property
    def state(self) -> GeneralState:
        return self._state

    @model_validator(mode="after")
    def populate(self, info: ValidationInfo) -> Self:
        request: GeneralPopulationRequest = info.context
        baseline = request.background.model_copy(deep=True)
        new_ids = add_case_records(request, baseline.domain_rows, self.new_records)
        ids = {
            role: new_ids.get(key, key) for role, key in self.record_bindings.items()
        }
        facts = bind_case_records(request.plan, baseline.domain_rows, ids)
        check_initial_state(request.plan.initial_state_checks, facts, baseline.as_of)
        added = add_case_messages(
            request,
            baseline,
            _resolve_message_records(self.new_messages, ids, new_ids),
            set(request.service_apps.values()),
        )
        # Validate cross-message constraints after appending the case correspondence.
        baseline = WorldBackground.model_validate(baseline.model_dump(mode="python"))
        messages = {event.id: event for event in baseline.events}
        messages.update(added)
        if ids.keys() & self.evidence_bindings.keys():
            raise ValueError("Record and evidence role names must be distinct")
        evidence = {}
        for role, key in self.evidence_bindings.items():
            event = messages.get(key)
            if event is None:
                raise ValueError(
                    f"Evidence role {role!r} needs a seeded message ID or new message key"
                )
            evidence[role] = event
        applications = {}
        services = {app: service for service, app in request.service_apps.items()}
        for role, event in evidence.items():
            if event.app not in services:
                raise ValueError(
                    f"The task has no public tool for evidence in {event.app!r}"
                )
            applications[role] = {
                "id": event.id,
                "service_id": services[event.app],
                "resource": f"{event.app}_message",
                "thread_id": event.thread_id,
            }
        records = {
            role.role: {"entity": role.entity, "id": ids[role.role]}
            for role in request.plan.initial_conditions
            if isinstance(role, RecordPresent)
        }
        references = {
            "roles": {**ids, **{role: event.id for role, event in evidence.items()}},
            "records": records,
            "applications": applications,
        }
        self._state = GeneralState(baseline, references)
        return self


@dataclass(frozen=True)
class GeneralCaseRequest:
    plan: TaskPlan
    scenario_id: str
    initial: JsonObject
    references: JsonObject
    private_ids: set[str]


class GeneralCase(ContractModel):
    instruction: NonBlankText
    verifier: GeneralVerifier
    solution: ReferenceSolution

    @model_validator(mode="after")
    def check_public_contract(self, info: ValidationInfo) -> Self:
        request: GeneralCaseRequest = info.context
        plan = request.plan
        if self.solution.search_alternatives:
            raise ValueError("Search-thread controls belong to typed search tasks")
        public_ids = {
            request.references["records"][role]["id"]
            for role in plan.public_record_roles
        }
        public = self.instruction.casefold()
        for locator in request.private_ids - public_ids:
            if locator.casefold() in public:
                raise ValueError(
                    "Public instructions must not expose a private record, person, message or thread ID"
                )
        used = {action.tool_id for action in self.solution.actions}
        if missing := set(plan.required_tool_ids) - used:
            raise ValueError(
                f"The reference must exercise the required tools: {sorted(missing)}"
            )
        for action in (
            *self.solution.actions,
            *self.solution.wrong_actions,
            *self.solution.side_effect_actions,
        ):
            if action.tool_id not in plan.allowed_tool_ids:
                raise ValueError(
                    f"Use a task-scoped tool instead of {action.tool_id!r}"
                )
        if (
            self.verifier.rubric is not None
            and self.solution.final_answer
            and self.solution.final_answer.casefold() in public
        ):
            raise ValueError("The public request discloses the reference answer")
        if (
            self.solution.actions == self.solution.wrong_actions
            and self.solution.final_answer == self.solution.wrong_answer
        ):
            raise ValueError(
                "Supply a plausible incorrect attempt distinct from the reference"
            )
        return self


def _receipt_sample(value: JsonValue) -> JsonValue:
    """Show a real payload's field structure and one example from each collection."""
    if isinstance(value, dict):
        return {key: _receipt_sample(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_receipt_sample(v) for v in value[:1]]
    if isinstance(value, str):
        return value[:160]
    return value


async def general_scenario(
    world: WorldDefinition,
    family: TaskFamilySpec,
    plan: TaskPlan,
    scenario_id: str,
    seed: str,
    historical_days: int,
    parameters: JsonObject,
    background: WorldBackground,
    config: WorldConfig,
    generator: StructuredGenerator,
    report: BundleValidationReport,
    progress: StageProgress,
) -> ScenarioArtifacts:
    tools = [tool for tool in world.catalog.tools if tool.id in plan.allowed_tool_ids]
    scoped_services = {
        tool.service_id for tool in tools if isinstance(tool, ProviderToolSpec)
    }
    apps = {
        service.id: service.app
        for service in world.services.services
        if service.id in scoped_services
    }
    context = {
        "scenario_id": scenario_id,
        "parameters": parameters,
        "company": world.company.model_dump(mode="json"),
        "domain": world.domain.model_dump(mode="json"),
        "service_apps": apps,
        "tools": [tool.model_dump(mode="json") for tool in tools],
        "plan": plan.model_dump(mode="json"),
    }
    with progress(f"populating the starting facts for {scenario_id}"):
        prompt = render_prompt(
            __package__,
            "general_population.jinja2",
            context={
                **context,
                "baseline": background.model_dump(mode="json"),
                "window_start": (
                    background.as_of - timedelta(days=historical_days)
                ).isoformat(),
            },
            response_model=GeneralPopulation,
        )
        report.prompt_versions["general_population"] = prompt.revision
        population = await generator.generate(
            system_prompt=prompt.system,
            user_prompt=prompt.user,
            response_model=GeneralPopulation,
            settings=config.generation.model_for("state"),
            validation_context=GeneralPopulationRequest(
                world.domain, plan, background, seed, historical_days, apps
            ),
        )
    state = population.state
    dataset = state.background
    provider = next(iter(world.manifest.provider_versions))
    provider_seed, _ = build_evidence(
        provider,
        world.services,
        [],
        {},
        {},
        seed,
        background=dataset,
        clock=dataset.as_of,
    )
    rows = dataset.domain_rows
    with world.open_session(
        domain_seed=rows,
        provider_seed=provider_seed,
        allowed_tool_ids=plan.allowed_tool_ids,
    ) as session:
        initial = session.state()
    app_ids = {person.id for person in (*dataset.customers, *dataset.employees)}
    for event in dataset.events:
        app_ids.add(event.id)
        if event.thread_id:
            app_ids.add(event.thread_id)
        if event.app == "slack":
            app_ids.add(f"{event.at.timestamp():.6f}")
    slack = initial["provider"].get("slack")
    if slack is not None:
        if provider == "env0":
            slack = slack["workspaces"]["workspace_001"]
        app_ids.update(channel["id"] for channel in slack["channels"])
    state.references["private_ids"] = sorted(app_ids)
    all_ids = app_ids | {row["id"] for table in rows.values() for row in table}
    request = GeneralCaseRequest(plan, scenario_id, initial, state.references, all_ids)
    version = digest_json(
        {"domain": rows, "provider": provider_seed, "references": state.references}
    )
    verifier_model = config.generation.model_for("verifiers")
    feedback = None
    for attempt in range(1, 4):
        with progress(
            f"authoring the task and grader for {scenario_id} (attempt {attempt})"
        ):
            prompt = render_prompt(
                __package__,
                "general_case.jinja2",
                context={
                    **context,
                    "clock": dataset.as_of.isoformat(),
                    "references": state.references,
                    "initial": initial,
                    "query_functions": sorted(QUERY_FUNCTIONS),
                    "feedback": feedback,
                },
                response_model=GeneralCase,
            )
            report.prompt_versions["general_case"] = prompt.revision
            case = await generator.generate(
                system_prompt=prompt.system,
                user_prompt=prompt.user,
                settings=verifier_model,
                response_model=GeneralCase,
                validation_context=request,
            )
        verifier = VerifierSpec(provider=provider, general=case.verifier, assertions=[])
        item = ScenarioArtifacts(
            plan=plan,
            references=state.references,
            domain_rows=rows,
            provider_seed=provider_seed,
            scenario=ScenarioSpec(
                id=scenario_id,
                family_id=family.id,
                task_plan_id=plan.id,
                world_revision=world.manifest.world_revision,
                state_revision=version,
                verifier_revision=digest_json(verifier.model_dump(mode="json")),
                clock=dataset.as_of,
                parameters=parameters,
            ),
            task=TaskSpec(
                scenario_id=scenario_id,
                family_id=family.id,
                task_plan_id=plan.id,
                instruction=case.instruction,
                difficulty=plan.difficulty_target,
                required_tool_ids=plan.required_tool_ids,
                allowed_tool_ids=plan.allowed_tool_ids,
            ),
            verifier=verifier,
            reference_solution=case.solution,
            validation_report=ScenarioValidationReport(status="unverified"),
        )
        judge = (
            generator_judge(generator, verifier_model, asyncio.get_running_loop())
            if case.verifier.rubric
            else None
        )
        receipts: list[JsonObject] = []

        def observe_reference(
            tool_id: str, args: JsonObject, result: JsonValue
        ) -> None:
            if len(receipts) < 24:
                receipts.append(
                    {
                        "tool_id": tool_id,
                        "arguments_preview": json.dumps(
                            _receipt_sample(args), ensure_ascii=False
                        )[:600],
                        "result_preview": json.dumps(
                            _receipt_sample(result), ensure_ascii=False
                        )[:1200],
                    }
                )

        with progress(f"replaying the task and grade controls for {scenario_id}"):
            try:
                item.validation_report = await asyncio.to_thread(
                    validate_replays,
                    world,
                    item,
                    judge=judge,
                    observe_reference=observe_reference,
                )
            except InfeasibleScenario as error:
                if attempt == 3:
                    raise
                feedback = {
                    "previous_case": case.model_dump(mode="json"),
                    "error": str(error),
                    "reference_receipts": receipts,
                }
            else:
                return item
    raise AssertionError(
        "Replay either returns the published case or raises on the last attempt"
    )
