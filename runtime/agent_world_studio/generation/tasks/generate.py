"""Generate structured families and plans against a validated tool catalog."""

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from random import Random
from typing import Self

import httpx
from pydantic import (
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationError,
    ValidationInfo,
    model_validator,
)

from ...artifacts import artifact_revision, check_new_output, hash_file, write_json
from ...config import WorldConfig, parse_workflow_config
from ...llm.client import (
    InvalidModelResponse,
    OpenAICompatibleGenerator,
    StructuredGenerator,
)
from ...llm.rendering import render_prompt
from ...models import ContractModel, DomainToolSpec, ModelSettings, ProviderToolSpec
from ...runtime.world import load_world
from ...task_plans import (
    PlanRejection,
    TaskFamilyDraft,
    TaskFamilySpec,
    TaskPlan,
    TaskPlanManifest,
    TaskPlanReport,
    TaskPlans,
)
from .. import gather_batch
from ..progress import StageProgress, generation_stage
from .behaviors import generate_behavior_plans
from .capabilities import PlanningContracts, ToolCapabilities
from .choices import FamilyMenu, PlanChoice
from .validation import (
    can_branch_on,
    check_family,
    check_plan,
    plan_structure,
    require_runtime_validation,
    summarize,
)


@dataclass
class FamilyRequest:
    world: PlanningContracts
    count: int
    available_services: set[str]


class FamilyProposals(ContractModel):
    families: list[TaskFamilyDraft]
    conditional_family_id: str | None = None

    @model_validator(mode="after")
    def check_proposals(self, info: ValidationInfo) -> Self:
        request: FamilyRequest = info.context
        if (
            len(self.families) != request.count
            or len({f.id for f in self.families}) != request.count
        ):
            raise ValueError(
                f"Propose exactly {request.count} families with unique IDs"
            )
        for family in self.families:
            check_family(request.world, family)
            if (
                unavailable := set(family.required_services)
                - request.available_services
            ):
                raise ValueError(
                    f"Family {family.id!r} requires services without supported "
                    f"task-generation operations: {sorted(unavailable)}. "
                    f"Available services: {sorted(request.available_services)}."
                )
            menu = FamilyMenu(request.world, family)
            if family.id == self.conditional_family_id:
                if (
                    not any(
                        r.domain_field is not None and can_branch_on(r.domain_field)
                        for r in menu.reads.values()
                    )
                    or sum(r.kind in {"string", "enum"} for r in menu.reads.values())
                    < 2
                ):
                    raise ValueError(
                        "The conditional family needs a readable branch field and two text sources"
                    )
        family_ids = {f.id for f in self.families}
        if (
            request.count >= 5 or self.conditional_family_id is not None
        ) and self.conditional_family_id not in family_ids:
            raise ValueError("Choose conditional_family_id from the proposed families")
        return self


@dataclass
class PlanRequest:
    world: PlanningContracts
    family: TaskFamilyDraft
    plans: list[TaskPlan]
    report: TaskPlanReport
    menu: FamilyMenu
    plan_id: str
    excluded_structures: set[str]
    require_condition: bool
    validation_attempts: int = 0
    previous_failure: str | None = None

    def reject(self, reason: str) -> None:
        self.report.rejected += 1
        self.report.rejections.append(
            PlanRejection(family_id=self.family.id, plan_id=self.plan_id, reason=reason)
        )


def _check_new_workflow(
    plan: TaskPlan, previous_plans: list[TaskPlan], excluded_structures: set[str]
) -> None:
    if plan_structure(plan) in excluded_structures:
        raise ValueError(
            "Another family already has this observable workflow. Select a different evidence source, write operation, or a real conditional branch with a different fallback. Changing field names, context records or recipients alone is insufficient."
        )
    for previous in previous_plans:
        if previous.id == plan.id:
            raise ValueError(f"Duplicate plan ID {plan.id!r}")
        if previous.model_dump(exclude={"id"}) == plan.model_dump(exclude={"id"}):
            raise ValueError(f"Exact duplicate of plan {previous.id!r}")


class ProposedPlan(PlanChoice):
    _plan: TaskPlan = PrivateAttr()

    @model_validator(mode="wrap")
    @classmethod
    def check_proposal(
        cls, raw: object, handler: ModelWrapValidatorHandler[Self], info: ValidationInfo
    ) -> Self:
        request: PlanRequest = info.context
        request.validation_attempts += 1
        request.report.attempted += 1
        try:
            choice = handler(raw)
            if request.require_condition and not any(
                write.condition for write in (choice, *choice.then)
            ):
                raise ValueError(
                    "The designated conditional plan must include a condition"
                )
            plan = request.menu.compile(choice, request.plan_id)
            check_plan(request.world, request.family, plan)
            _check_new_workflow(plan, request.plans, request.excluded_structures)
            choice._plan = plan
            return choice
        except ValueError as error:
            if isinstance(error, ValidationError):
                reason = "; ".join(
                    f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}"
                    for issue in error.errors(include_input=False)
                )
            else:
                reason = str(error)
            request.reject(reason)
            raise


def _world_context(
    world: PlanningContracts, family: TaskFamilyDraft | None = None
) -> dict:
    domain = world.domain
    catalog = world.catalog
    tools = ToolCapabilities(catalog.tools)
    entities = {}
    for name, entity in domain.entities.items():
        if family and name not in family.required_entities:
            continue
        reads = {}
        for tool in catalog.tools:
            if isinstance(tool, DomainToolSpec) and tool.entity == name:
                fields = [
                    f for f in entity.fields if tool.id in tools.read_field(name, f)
                ]
                if fields:
                    reads[tool.id] = fields
        entities[name] = {
            "fields": {
                n: f.model_dump(exclude_none=True) for n, f in entity.fields.items()
            },
            "get_tools": reads,
            "creates": tools.creation_schemas(name),
            "updates": {
                field: ids
                for field in domain.writable_fields.get(name, [])
                if (ids := tools.update_field(name, field))
            },
        }
    services = {}
    for service in world.services.services:
        if family and service.id not in family.required_services:
            continue
        if service.app not in {"gmail", "slack"}:
            continue
        read = tools.read_evidence(service.id)
        send = tools.send_email(service.id)
        reply = tools.reply_email(service.id)
        if read or send or reply:
            services[service.id] = {
                "app": service.app,
                "read_evidence": read,
                "send_email": send,
                "reply_email": reply,
                "post_slack": tools.post_slack(service.id, threaded=False),
                "reply_slack": tools.post_slack(service.id, threaded=True),
            }
    return {"entities": entities, "services": services}


async def _generate(
    world: PlanningContracts,
    config: WorldConfig,
    output: Path,
    model: ModelSettings,
    generator: StructuredGenerator,
    report: TaskPlanReport,
    progress: StageProgress,
    config_dir: Path,
) -> dict[str, int]:
    options = config.tasks
    seed = options.seed if options.seed is not None else config.generation.seed
    company = world.company
    context = _world_context(world)
    for service in world.services.services:
        if options.behaviors is None and service.id not in context["services"]:
            report.warnings.append(
                f"Service {service.id!r} ({service.app}) has no supported task-generation operations."
            )
    if options.behaviors is not None:
        bundle, prompt_versions = await generate_behavior_plans(
            world,
            options,
            model,
            generator,
            report,
            progress,
            seed,
            config_dir=config_dir,
        )
        return _publish_plans(
            world,
            config,
            output,
            model,
            report,
            progress,
            seed,
            context,
            bundle,
            prompt_versions,
        )
    family_prompt = render_prompt(
        __package__,
        "families.jinja2",
        context={
            "company": company.name,
            "processes": [p.model_dump() for p in company.business_processes],
            "capabilities": context,
            "settings": options.model_dump(
                mode="json", exclude_none=True, exclude={"behavior_catalog"}
            ),
            "seed": seed,
        },
        response_model=FamilyProposals,
    )
    with progress("proposing task families"):
        drafts = await generator.generate(
            system_prompt=family_prompt.system,
            user_prompt=family_prompt.user,
            response_model=FamilyProposals,
            settings=model,
            validation_context=FamilyRequest(
                world, options.families, set(context["services"])
            ),
        )
    order = list(drafts.families)
    Random(seed).shuffle(order)
    by_family: dict[str, list[TaskPlan]] = {family.id: [] for family in order}
    all_plans: list[TaskPlan] = []
    failed_slots: list[str] = []
    prompt_versions = {"families": family_prompt.revision}

    def saved_plans() -> TaskPlans:
        return TaskPlans(
            families=[
                TaskFamilySpec(**family.model_dump(), plans=by_family[family.id])
                for family in order
                if by_family[family.id]
            ]
        )

    async def propose(request: PlanRequest) -> TaskPlan | str:
        family = request.family
        plans = by_family[family.id]
        request.excluded_structures = (
            set() if plans else {plan_structure(p) for p in all_plans}
        )
        prompt = render_prompt(
            __package__,
            "plans.jinja2",
            response_model=ProposedPlan,
            context={
                "family": family.description,
                "required_services": family.required_services,
                "choices": request.menu.describe(),
                "seed": seed,
                "previous_plans": [
                    p.instruction_template.splitlines()[:2] for p in plans
                ],
                "conditional": request.require_condition,
                "previous_failure": request.previous_failure,
                "other_workflows": sorted(request.excluded_structures),
            },
        )
        prompt_versions["plans"] = prompt.revision
        before = request.validation_attempts
        action = "retrying" if request.previous_failure is not None else "proposing"
        try:
            with progress(f"{action} task plan {request.plan_id}"):
                proposal = await generator.generate(
                    system_prompt=prompt.system,
                    user_prompt=prompt.user,
                    response_model=ProposedPlan,
                    settings=model,
                    validation_context=request,
                )
        except InvalidModelResponse as error:
            if request.validation_attempts == before:
                # Invalid JSON never reaches the model validator.
                report.attempted += 1
                request.reject(str(error))
            return str(error)
        return proposal._plan

    for group in batched(order, options.max_concurrency):
        menus = {family.id: FamilyMenu(world, family) for family in group}
        for index in range(options.plans_per_family):
            pending = [
                PlanRequest(
                    world,
                    family,
                    all_plans,
                    report,
                    menus[family.id],
                    f"{family.id}_{index + 1:03}",
                    set(),
                    family.id == drafts.conditional_family_id and index == 0,
                )
                for family in group
            ]
            for _ in range(2):
                candidates = await gather_batch(
                    [propose(request) for request in pending]
                )
                retry = []
                accepted: list[TaskPlan] = []
                for request, candidate in zip(pending, candidates, strict=True):
                    plans = by_family[request.family.id]
                    if accepted and isinstance(candidate, TaskPlan):
                        # Sibling proposals saw the same snapshot. Resolve conflicts in
                        # submission order before making either plan visible on disk.
                        try:
                            _check_new_workflow(
                                candidate,
                                accepted,
                                set()
                                if plans
                                else {plan_structure(p) for p in accepted},
                            )
                        except ValueError as error:
                            candidate = str(error)
                            request.reject(candidate)
                    if isinstance(candidate, str):
                        request.previous_failure = candidate
                        retry.append(request)
                    else:
                        plans.append(candidate)
                        accepted.append(candidate)
                        report.accepted += 1
                if accepted:
                    all_plans.extend(accepted)
                    partial = saved_plans()
                    report.signatures, report.near_duplicates, report.coverage = (
                        summarize(partial)
                    )
                    write_json(output / "tasks.json", partial)
                write_json(output / "validation_report.json", report)
                pending = retry
                if not pending:
                    break
            failed_slots.extend(request.plan_id for request in pending)
    if failed_slots:
        raise ValueError(
            f"Plan slots exhausted their bounded proposals: {', '.join(failed_slots)}"
        )
    return _publish_plans(
        world,
        config,
        output,
        model,
        report,
        progress,
        seed,
        context,
        saved_plans(),
        prompt_versions,
    )


def _publish_plans(
    world: PlanningContracts,
    config: WorldConfig,
    output: Path,
    model: ModelSettings,
    report: TaskPlanReport,
    progress: StageProgress,
    seed: int,
    context: dict,
    bundle: TaskPlans,
    prompt_versions: dict[str, str],
) -> dict[str, int]:
    options = config.tasks
    with progress("checking task plan coverage"):
        report.signatures, report.near_duplicates, report.coverage = summarize(bundle)
        used_services = {
            tool.service_id
            for tool in world.catalog.tools
            if isinstance(tool, ProviderToolSpec)
            and tool.id in report.coverage["tools"]
        }
        for service_id, operations in context["services"].items():
            if service_id not in used_services:
                report.warnings.append(
                    f"No accepted task plan uses service {service_id!r} ({operations['app']})."
                )
        if report.near_duplicates:
            report.warnings.append(
                "Review near-duplicate plans with matching tools, state and outcome structure."
            )
        if (
            options.behaviors is None
            and options.families >= 5
            and (
                not report.coverage["conditional_plans"]
                or report.coverage["distinct_structures"] < options.families
            )
        ):
            raise ValueError(
                "Task generation missed the structural coverage or conditional-reasoning target"
            )
    with progress("writing task plan artifacts"):
        report.status = "passed"
        write_json(output / "tasks.json", bundle)
        write_json(output / "validation_report.json", report)
        hashes = {
            name: hash_file(output / name)
            for name in ("tasks.json", "validation_report.json")
        }
        manifest = TaskPlanManifest(
            world_id=report.world_id,
            world_revision=report.world_revision,
            task_plans_revision=artifact_revision(hashes),
            artifact_hashes=hashes,
            model_versions={"tasks": model.model},
            prompt_versions=prompt_versions,
            generation={
                "tasks": options.model_dump(mode="json", exclude_none=True),
                "model": model.model_dump(mode="json"),
                "seed": seed,
            },
            status="passed",
        )
        write_json(output / "manifest.json", manifest)

    return {
        "Task plans": report.accepted,
        "Families": len(bundle.families),
        "Rejected proposals": report.rejected,
    }


async def generate_tasks(
    *,
    world_path: str | Path | None = None,
    config: str | Path,
    output_dir: str | Path | None = None,
    generator: StructuredGenerator | None = None,
    progress: StageProgress = nullcontext,
) -> Path:
    with generation_stage(progress, "generating task plans") as summary:
        config_path = Path(config)
        workflow = parse_workflow_config(config_path.read_bytes())
        settings = workflow.world_config()
        layout = workflow.layout(config_path)
        source = Path(world_path) if world_path is not None else layout.world
        with progress("loading the world for task planning"):
            world = load_world(source)
            require_runtime_validation(world)
        model = settings.generation.model_for("tasks")
        output = check_new_output(
            Path(output_dir) if output_dir is not None else layout.task_plans, [source]
        )
        report = TaskPlanReport(
            world_id=world.manifest.world_id,
            world_revision=world.manifest.world_revision,
            status="running",
            warnings=[
                "Static feasibility only. Stage 03 verifies solvability and scoring through replay."
            ],
        )
        try:
            write_json(output / "validation_report.json", report)
            contracts = PlanningContracts.from_world(world)
            if generator is None:
                async with httpx.AsyncClient() as client:
                    summary.counts = await _generate(
                        contracts,
                        settings,
                        output,
                        model,
                        OpenAICompatibleGenerator(client),
                        report,
                        progress,
                        config_path.parent,
                    )
            else:
                summary.counts = await _generate(
                    contracts,
                    settings,
                    output,
                    model,
                    generator,
                    report,
                    progress,
                    config_path.parent,
                )
        except (Exception, asyncio.CancelledError) as error:
            report.status = "failed"
            report.errors.append(str(error) or type(error).__name__)
            write_json(output / "validation_report.json", report)
            raise
        return output
