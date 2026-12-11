"""Generate and publish validated scenario bundles from immutable worlds and plans."""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import batched
from pathlib import Path
from random import Random
from typing import Self

import httpx
from pydantic import JsonValue, ValidationError, ValidationInfo, model_validator

from ...artifacts import digest_json, write_json
from ...chronology import ChronologyViolation
from ...config import WorldConfig, parse_workflow_config
from ...llm.client import (
    InvalidModelResponse,
    OpenAICompatibleGenerator,
    StructuredGenerator,
)
from ...llm.rendering import render_prompt
from ...models import ContractModel, JsonObject, NonBlankText
from ...runtime.domain_store import DomainRows
from ...runtime.world import WorldDefinition, load_world
from ...runtime.seeds import scenario_time, stable_id
from ...scenarios import (
    BundleValidationReport,
    EmailSent,
    FieldEquals,
    NewRecord,
    SlackMessageAdded,
    InfeasibleScenario,
    RealizedBranch,
    ScenarioArtifacts,
    ScenarioSpec,
    WorldBackground,
    ScenarioValidationReport,
)
from ...task_plans import (
    EmailBodyMatch,
    EvidencePresent,
    CategoryParameter,
    FieldChanged,
    RecordPresent,
    ResponseSent,
    SlackPosted,
    TaskFamilySpec,
    TaskPlan,
)
from ...verification import validate_replays
from ...verification.email import email_body_matches
from ...verification.slack import slack_messages
from .. import gather_batch
from ..progress import StageProgress, generation_stage
from ..tasks.validation import load_task_plans, resolve_policies
from ..verifiers import compile_verifier
from .applications import build_evidence, gmail_sender_bindings, validate_evidence
from .background import build_background, load_or_generate_background
from .case_population import CasePopulation, CaseRequest
from .search import SearchClues, SearchResult
from .records import (
    ContentRequest,
    Layout,
    ScenarioContent,
    layout_for,
    plan_branch,
)
from .instructions import render_task
from .reference import build_solution
from .sampling import SamplingGroup, date_ordering


@dataclass(frozen=True)
class NegativeRequest:
    expected: str
    current: JsonValue
    body_match: EmailBodyMatch = "exact"


class NegativeCase(ContractModel):
    wrong_value: NonBlankText

    @model_validator(mode="after")
    def check_distinct(self, info: ValidationInfo) -> Self:
        request: NegativeRequest = info.context
        if self.wrong_value == request.current or email_body_matches(
            self.wrong_value, request.expected, request.body_match
        ):
            raise ValueError(
                "Negative case must differ from the current and required values"
            )
        return self


@dataclass
class StartingState:
    layout: Layout
    rows: DomainRows
    ids: dict[str, str]
    facts: dict[str, JsonObject]
    signals: dict[str, JsonObject]
    provider_seed: JsonObject
    clock: datetime
    sampling: list[SamplingGroup]
    sender_bindings: dict[str, str]
    search_clues: SearchClues | None = None
    search_result: SearchResult | None = None


async def _legacy_state(
    world: WorldDefinition,
    family: TaskFamilySpec,
    plan: TaskPlan,
    scenario_id: str,
    variant: int,
    parameters: JsonObject,
    seed: str,
    historical_days: int,
    evidence: list[EvidencePresent],
    provider: str,
    distractor_id: str,
    background: WorldBackground | None,
    config: WorldConfig,
    generator: StructuredGenerator,
    report: BundleValidationReport,
) -> StartingState:
    effect = plan.writes[0]
    layout = layout_for(world.domain, plan)
    clock = scenario_time(seed, historical_days)
    decision = next((step for step in plan.writes if step.condition is not None), None)
    if decision is not None:
        layout.branch = plan_branch(
            world.domain, layout.entities, decision, variant, seed
        )
    field_specs = {
        role: {
            k: v.model_dump(mode="json")
            for k, v in world.domain.entities[entity].fields.items()
            if v.type != "reference"
        }
        for role, entity in layout.entities.items()
    }
    prompt = render_prompt(
        __package__,
        "content.jinja2",
        context={
            "scenario_id": scenario_id,
            "seed": report.seed,
            "parameters": parameters,
            "company": world.company.name,
            "scale": world.company.scale.model_dump() if world.company.scale else {},
            "family": family.description,
            "task": plan.model_dump(mode="json"),
            "fields_by_role": field_specs,
            "scenario_clock": clock.isoformat(),
            "evidence_roles": [x.role for x in evidence],
            "variant_branch": layout.branch.model_dump(mode="json")
            if layout.branch
            else None,
        },
        response_model=ScenarioContent,
    )
    report.prompt_versions["state"] = prompt.revision
    content = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        response_model=ScenarioContent,
        settings=config.generation.model_for("state"),
        validation_context=ContentRequest(
            world.domain,
            layout,
            {x.role for x in evidence},
            plan,
            seed,
            variant,
            historical_days,
        ),
    )
    materialized = content._materialized
    rows, ids, facts = materialized.rows, materialized.ids, materialized.facts
    if background is not None:
        for entity, records in background.domain_rows.items():
            rows.setdefault(entity, []).extend(records)
    sender_bindings = gmail_sender_bindings(
        world.domain, layout.entities, facts, world.services, evidence
    )
    other_channel = (
        f"C{distractor_id[:10]}" if isinstance(effect, SlackPosted) else None
    )
    provider_seed, signals = build_evidence(
        provider,
        world.services,
        evidence,
        materialized.evidence,
        ids,
        seed,
        historical_days=historical_days,
        sender_bindings=sender_bindings,
        background=background,
        unrelated_slack_channel=other_channel,
        unrelated_message_id=distractor_id
        if isinstance(effect, ResponseSent) and effect.reply_to_role
        else None,
    )
    return StartingState(
        layout,
        rows,
        ids,
        facts,
        signals,
        provider_seed,
        clock,
        content.sampling,
        sender_bindings,
    )


async def _behavior_state(
    world: WorldDefinition,
    plan: TaskPlan,
    scenario_id: str,
    seed: str,
    historical_days: int,
    evidence: list[EvidencePresent],
    provider: str,
    background: WorldBackground,
    config: WorldConfig,
    generator: StructuredGenerator,
    report: BundleValidationReport,
) -> StartingState:
    roles = [r for r in plan.initial_conditions if isinstance(r, RecordPresent)]
    layout = Layout(
        {r.role: r.entity for r in roles}, {r.role: r.references for r in roles}
    )
    prompt = render_prompt(
        __package__,
        "case_population.jinja2",
        context={
            "scenario_id": scenario_id,
            "company": world.company.name,
            "record_roles": layout.entities,
            "task": plan.model_dump(mode="json"),
            "domain": world.domain.model_dump(mode="json"),
            "baseline": background.model_dump(mode="json"),
            "window_start": (
                background.as_of - timedelta(days=historical_days)
            ).isoformat(),
        },
        response_model=CasePopulation,
    )
    report.prompt_versions["case_population"] = prompt.revision
    proposal = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        settings=config.generation.model_for("state"),
        response_model=CasePopulation,
        validation_context=CaseRequest(
            world.domain, plan, background, seed, historical_days
        ),
    )
    case = proposal.case
    provider_seed, _ = build_evidence(
        provider,
        world.services,
        [],
        {},
        {},
        seed,
        background=case.background,
        clock=background.as_of,
    )
    senders = gmail_sender_bindings(
        world.domain, layout.entities, case.facts, world.services, evidence
    )
    return StartingState(
        layout,
        case.background.domain_rows,
        case.ids,
        case.facts,
        case.signals,
        provider_seed,
        background.as_of,
        [],
        senders,
        proposal.search,
        case.search,
    )


async def _scenario(
    world: WorldDefinition,
    family: TaskFamilySpec,
    plan: TaskPlan,
    variant: int,
    config: WorldConfig,
    generator: StructuredGenerator,
    report: BundleValidationReport,
    replay_pool: ThreadPoolExecutor | None = None,
    background: WorldBackground | None = None,
    progress: StageProgress = nullcontext,
) -> ScenarioArtifacts:
    scenario_id = f"{plan.id}-v{variant:03}"
    with progress(f"generating initial state for {scenario_id}"):
        seed = f"{report.seed}:{world.manifest.world_revision}:{scenario_id}"
        sample = Random(seed)
        parameters = {
            param.name: sample.choice(param.values)
            if isinstance(param, CategoryParameter)
            else sample.randint(param.min, param.max)
            for param in family.parameter_definitions
        }
        days = world.company.scale.historical_days if world.company.scale else None
        historical_days = 1 if days is None else days
        if plan.behavior_kind == "general":
            from .general import general_scenario

            if background is None:
                raise InfeasibleScenario("A general task requires saved company data")
            return await general_scenario(
                world,
                family,
                plan,
                scenario_id,
                seed,
                historical_days,
                parameters,
                background,
                config,
                generator,
                report,
                progress,
            )
        policies = resolve_policies(world, plan)
        effects = plan.writes
        if not effects:
            raise InfeasibleScenario("The verifier needs a substantive write outcome")
        effect = effects[0]
        decision = next((step for step in effects if step.condition is not None), None)
        evidence = [
            r for r in plan.initial_conditions if isinstance(r, EvidencePresent)
        ]
        provider = next(iter(world.manifest.provider_versions))
        distractor_id = stable_id(seed, "_distractor")
        if plan.behavior_kind is not None:
            if background is None:
                raise InfeasibleScenario(
                    "Behavior-directed plans require a saved company population"
                )
            state = await _behavior_state(
                world,
                plan,
                scenario_id,
                seed,
                historical_days,
                evidence,
                provider,
                background,
                config,
                generator,
                report,
            )
        else:
            state = await _legacy_state(
                world,
                family,
                plan,
                scenario_id,
                variant,
                parameters,
                seed,
                historical_days,
                evidence,
                provider,
                distractor_id,
                background,
                config,
                generator,
                report,
            )
        rows, ids, facts, signals = state.rows, state.ids, state.facts, state.signals
        layout, provider_seed = state.layout, state.provider_seed
        other_channel = (
            f"C{distractor_id[:10]}" if isinstance(effect, SlackPosted) else None
        )
        if state.search_result is not None:
            distractor_id = state.search_result.other_topic.id
        thread_timestamps = {}
        if any(isinstance(step, SlackPosted) for step in effects):
            thread_timestamps = {
                m["channel_id"]: m["ts"]
                for m in slack_messages(provider_seed["slack"], provider)
            }
    with progress(f"building the verifier for {scenario_id}"):
        verifier = compile_verifier(
            effect,
            additional=tuple(effects[1:]),
            thread_timestamps=thread_timestamps,
            ordering=tuple(
                date_ordering(state.sampling, layout.entities, ids, effects)
            ),
            provider=provider,
            entities=layout.entities,
            ids=ids,
            facts={**facts, **signals},
            rows=rows,
            references=layout.references,
            policies=policies,
        )
        target = verifier.assertions[0]
        assert isinstance(
            target, (FieldEquals, EmailSent, SlackMessageAdded, NewRecord)
        )
        if isinstance(target, FieldEquals):
            expected = target.expected
        elif isinstance(target, SlackMessageAdded):
            expected = target.text
        elif isinstance(target, NewRecord):
            expected = target.values[effect.field]
        else:
            expected = target.body
        current = (
            facts[effect.role].get(effect.field)
            if isinstance(effect, FieldChanged)
            else None
        )
        negative_prompt = render_prompt(
            "agent_world_studio.generation.verifiers",
            "negative.jinja2",
            context={
                "instruction": plan.instruction_template,
                "required_value": expected,
                "current_value": current,
                "family": family.description,
            },
            response_model=NegativeCase,
        )
        report.prompt_versions["verifiers"] = negative_prompt.revision
        negative = await generator.generate(
            system_prompt=negative_prompt.system,
            user_prompt=negative_prompt.user,
            settings=config.generation.model_for("verifiers"),
            response_model=NegativeCase,
            validation_context=NegativeRequest(
                expected,
                current,
                target.body_match if isinstance(target, EmailSent) else "exact",
            ),
        )
    with progress(f"building the reference solution for {scenario_id}"):
        public_ids = {req.role: ids[req.role] for req in plan.initial_conditions}
        app_names = {svc.id: svc.app for svc in world.services.services}
        task = render_task(
            plan=plan,
            family_id=family.id,
            scenario_id=scenario_id,
            public_ids=public_ids,
            app_names=app_names,
            search=state.search_clues,
            policies=policies,
        )
        references = {
            "roles": dict(ids),
            "records": {
                role: {"entity": entity, "id": ids[role]}
                for role, entity in layout.entities.items()
            },
            "applications": {
                req.role: {
                    "service_id": req.service_id,
                    "resource": "gmail_message"
                    if app_names[req.service_id] == "gmail"
                    else "slack_channel",
                    "id": ids[req.role],
                    "subject_id": ids[req.subject_role],
                    **(
                        {
                            "sender_binding": {
                                "role": req.subject_role,
                                "id": ids[req.subject_role],
                                "field": "email",
                            }
                        }
                        if req.role in state.sender_bindings
                        else {}
                    ),
                }
                for req in evidence
            },
        }
        scenario = ScenarioSpec(
            id=scenario_id,
            task_plan_id=plan.id,
            family_id=family.id,
            world_revision=world.manifest.world_revision,
            state_revision=digest_json(
                {"domain": rows, "provider": provider_seed, "references": references}
            ),
            verifier_revision=digest_json(verifier.model_dump(mode="json")),
            parameters=parameters,
            clock=state.clock,
            branch=RealizedBranch.from_effect(
                decision,
                facts[decision.condition.source.role][decision.condition.source.field],
            )
            if decision is not None
            else None,
            sampling=[group.model_dump(mode="json") for group in state.sampling],
        )
        with world.open_session(
            domain_seed=rows,
            provider_seed=provider_seed,
            allowed_tool_ids=task.allowed_tool_ids,
        ) as session:
            validate_evidence(
                session,
                provider,
                app_names,
                evidence,
                signals,
                ids,
                plan.required_tool_ids,
            )
            solution = build_solution(
                world=world,
                plan=plan,
                effect=effect,
                additional=tuple(effects[1:]),
                ids=public_ids,
                session=session,
                wrong_value=negative.wrong_value,
                search=state.search_clues,
                selected=state.search_result,
                distractor_id=distractor_id,
                distractor_thread_ts=thread_timestamps.get(other_channel),
            )
        artifacts = ScenarioArtifacts(
            plan=plan,
            scenario=scenario,
            task=task,
            domain_rows=rows,
            provider_seed=provider_seed,
            references=references,
            verifier=verifier,
            reference_solution=solution,
            validation_report=ScenarioValidationReport(status="unverified"),
        )
    with progress(f"replaying scenario {scenario_id}"):
        if replay_pool is None:
            artifacts.validation_report = validate_replays(world, artifacts)
        else:
            artifacts.validation_report = (
                await asyncio.get_running_loop().run_in_executor(
                    replay_pool, validate_replays, world, artifacts
                )
            )
    return artifacts


async def generate_scenarios(
    *,
    world_path: str | Path | None = None,
    plans_path: str | Path | None = None,
    config: str | Path,
    output_dir: str | Path | None = None,
    bundle_name: str | None = None,
    generator: StructuredGenerator | None = None,
    progress: StageProgress = nullcontext,
) -> Path:
    """Materialize variants, replay positive/negative cases, and publish accepted scenarios."""
    from ...runtime.bundle import begin_bundle

    if output_dir is not None and bundle_name is not None:
        raise ValueError("Specify either output_dir or bundle_name")
    async with AsyncExitStack() as stack:
        summary = stack.enter_context(
            generation_stage(progress, "generating scenarios")
        )
        if generator is None:
            client = await stack.enter_async_context(httpx.AsyncClient())
            generator = OpenAICompatibleGenerator(client)
        with progress("preparing the scenario bundle"):
            config_path = Path(config)
            workflow = parse_workflow_config(config_path.read_bytes())
            settings = workflow.world_config()
            layout = workflow.layout(config_path)
            source_world = Path(world_path) if world_path is not None else layout.world
            root = begin_bundle(
                world_path=source_world,
                plans_path=Path(plans_path)
                if plans_path is not None
                else layout.task_plans,
                output_dir=Path(output_dir)
                if output_dir is not None
                else layout.bundle(bundle_name),
            )
        summary.counts = await _generate_scenarios(
            settings, root, generator, progress, source_world
        )
        return root


async def _generate_scenarios(
    settings: WorldConfig,
    root: Path,
    generator: StructuredGenerator,
    progress: StageProgress,
    source_world: Path,
) -> dict[str, int]:
    from ...runtime.bundle import publish_bundle, write_scenario

    generation_models = {
        op: settings.generation.model_for(op) for op in ("state", "verifiers")
    }
    report = BundleValidationReport(
        status="unverified",
        attempted=0,
        accepted=0,
        rejected=0,
        families=[],
        rejections={},
        model_versions={op: model.model for op, model in generation_models.items()},
        prompt_versions={},
        generation={
            "backend": settings.scenarios.backend,
            "variants_per_plan": settings.scenarios.variants_per_plan,
            "max_concurrency": settings.scenarios.max_concurrency,
            "models": {
                op: model.model_dump(mode="json")
                for op, model in generation_models.items()
            },
        },
        seed=settings.scenarios.seed
        if settings.scenarios.seed is not None
        else settings.generation.seed,
    )
    try:
        world = load_world(root / "world")
        plans, _ = load_task_plans(world, root / "task_plans")
        with progress("building the shared scenario background"):
            if any(p.behavior_id for family in plans.families for p in family.plans):
                background = await load_or_generate_background(
                    source_world, world, settings, generator, plans
                )
                report.published_by_behavior = {
                    p.behavior_id: 0
                    for family in plans.families
                    for p in family.plans
                    if p.behavior_id
                }
            else:
                background = build_background(
                    world.manifest.world_revision,
                    world.company,
                    world.domain,
                    world.services,
                )
            if background is not None:
                write_json(root / "background.json", background)
        write_json(root / "validation_report.json", report)
        limit = settings.scenarios.max_concurrency

        async def produce(
            family: TaskFamilySpec, plan: TaskPlan, variant: int
        ) -> ScenarioArtifacts | str:
            try:
                return await _scenario(
                    world,
                    family,
                    plan,
                    variant,
                    settings,
                    generator,
                    report,
                    pool if limit > 1 else None,
                    background,
                    progress=progress,
                )
            except (
                ChronologyViolation,
                InfeasibleScenario,
                InvalidModelResponse,
                sqlite3.IntegrityError,
                ValidationError,
            ) as error:
                return str(error)

        variants = (
            (family, plan, variant)
            for family in plans.families
            for plan in family.plans
            for variant in range(1, settings.scenarios.variants_per_plan + 1)
        )
        passed_replays = 0
        with ThreadPoolExecutor(max_workers=limit) as pool:
            for batch in batched(variants, limit):
                report.attempted += len(batch)
                results = await gather_batch([produce(*entry) for entry in batch])
                for (family, plan, variant), result in zip(batch, results, strict=True):
                    if isinstance(result, str):
                        report.rejected += 1
                        report.rejections[f"{plan.id}-v{variant:03}"] = result
                    else:
                        with progress(f"writing scenario {result.scenario.id}"):
                            write_scenario(root, result)
                        report.accepted += 1
                        if plan.behavior_id:
                            report.published_by_behavior[plan.behavior_id] += 1
                        passed_replays += len(result.validation_report.replays)
                        if family.id not in report.families:
                            report.families.append(family.id)
                write_json(root / "validation_report.json", report)
        if not report.accepted:
            first_reason = next(
                iter(report.rejections.values()), "No task plans were supplied"
            )
            raise InfeasibleScenario(
                f"No scenario passed materialization and replay. First rejection: {first_reason}"
            )
        if report.accepted < 10 or len(report.families) < 3:
            report.warnings.append(
                "Stage 03 release evidence requires at least ten accepted scenarios across three families."
            )
        report.status = "passed"
        with progress("publishing the scenario bundle"):
            publish_bundle(root, report)
        return {
            "Published scenarios": report.accepted,
            "Rejected variants": report.rejected,
            "Passed replays": passed_replays,
        }
    except (Exception, asyncio.CancelledError) as error:
        report.status = "failed"
        report.errors.append(str(error) or type(error).__name__)
        write_json(root / "validation_report.json", report)
        raise
