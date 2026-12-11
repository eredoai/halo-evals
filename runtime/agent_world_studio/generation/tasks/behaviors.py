"""Select feasible catalog behaviors and bind authored tasks to public tools."""

import re
from dataclasses import dataclass
from importlib.resources import files
from itertools import batched
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, PrivateAttr, ValidationInfo, model_validator

from ...config import BehaviorSettings, TaskSettings
from ...llm.client import InvalidModelResponse, StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import (
    ContractModel,
    DomainToolSpec,
    EntityName,
    FieldName,
    ModelSettings,
    NonBlankText,
    ProviderToolSpec,
    ReferenceField,
)
from ...task_plans import (
    ArithmeticOperation,
    Calculation,
    EvidencePresent,
    PlanRejection,
    RecordPresent,
    ResponseSent,
    TaskFamilySpec,
    TaskPlan,
    TaskPlanReport,
    TaskPlans,
    Unchanged,
    ValueSource,
)
from .. import gather_batch
from ..progress import StageProgress
from .capabilities import PlanningContracts, ToolCapabilities, essential_readers
from .choices import public_instruction
from .validation import check_family, check_plan


@dataclass(frozen=True)
class Behavior:
    id: str
    kind: str
    guidance: str

    @property
    def description(self) -> str:
        return self.guidance.partition("\n")[0]


def catalog_entries(source: str) -> dict[str, str]:
    sections = re.split(r"^##[ \t]+(.+?)[ \t]*$", source, flags=re.MULTILINE)
    catalog = {}
    for name, body in zip(sections[1::2], sections[2::2], strict=True):
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]*", name)
            or not body.strip()
            or name in catalog
        ):
            raise ValueError(
                f"Each behavior needs a unique identifier heading and guidance: {name!r}"
            )
        catalog[name] = body.strip()
    if not catalog:
        raise ValueError("A behavior catalog needs at least one level-two heading")
    return catalog


def enabled_behaviors(
    settings: dict[str, BehaviorSettings], extra_catalog: Path | None = None
) -> list[Behavior]:
    catalog = catalog_entries(
        files("agent_world_studio").joinpath("behaviors.md").read_text(encoding="utf-8")
    )
    if extra_catalog is not None:
        extra = catalog_entries(extra_catalog.read_text(encoding="utf-8"))
        catalog.update(extra)
    selected = []
    for name, spec in settings.items():
        if name not in catalog and not spec.guidance:
            raise ValueError(
                f"Unknown behavior {name!r}. Supply guidance or add its heading to the behavior catalog"
            )
        default_kind = (
            name if name in {"direct_lookup", "calculate", "search"} else "general"
        )
        if name in catalog and spec.kind and spec.kind not in {default_kind, "general"}:
            raise ValueError(f"Built-in behavior {name!r} cannot change its kind")
        kind = spec.kind or default_kind
        guidance = "\n\n".join(
            part
            for part in (spec.guidance, catalog.get(name) or catalog.get(kind))
            if part
        )
        selected.append(Behavior(name, kind, guidance))
    return selected


@dataclass
class Operations:
    readers: dict[str, list[str]]
    recipients: list[str]
    text: list[str]
    numbers: list[str]
    subjects: list[str]
    sends: dict[str, str]
    search_services: dict[str, list[str]]

    @classmethod
    def from_world(cls, world: PlanningContracts) -> Self:
        tools = ToolCapabilities(world.catalog.tools)
        readers = {}
        recipients, text, numbers, subjects = [], [], [], []
        for entity, spec in world.domain.entities.items():
            if (email := spec.fields.get("email")) and email.type == "string":
                subjects.append(entity)
            for name, field in spec.fields.items():
                key = f"{entity}.{name}"
                if not (reads := tools.read_field(entity, name)):
                    continue
                readers[key] = reads
                if field.type == "string" and "email" in name.split("_"):
                    recipients.append(key)
                if field.type in {"string", "enum"}:
                    text.append(key)
                elif field.type in {"integer", "number"}:
                    numbers.append(key)
        sends, search_services = {}, {}
        shared_seed = (world.services.provider_seed_schema or {}).get("properties", {})
        for service in world.services.services:
            if service.app != "gmail" or not (
                service.seed_schema
                or isinstance(shared_seed, dict)
                and "gmail" in shared_seed
            ):
                continue
            if send := tools.send_email(service.id):
                sends[service.id] = send[0]
            search = tools.search_email(service.id)
            read = tools.read_evidence(service.id)
            reply = tools.reply_email(service.id)
            if search and read and reply:
                search_services[service.id] = [search[0], read[0], reply[0]]
        return cls(readers, recipients, text, numbers, subjects, sends, search_services)

    def unsupported(self, kind: str) -> str | None:
        if kind == "search":
            if not self.subjects or not self.search_services:
                return "Needs a subject with an email field and seedable Gmail with search, read and reply tools"
        elif kind in {"calculate", "direct_lookup"}:
            if not self.sends or not self.recipients:
                return "Needs a readable email address field and a seedable Gmail send tool"
            if kind == "direct_lookup" and not any(
                fact != recipient
                for fact in self.text + self.numbers
                for recipient in self.recipients
            ):
                return "Needs a readable text, enum or numeric fact distinct from its recipient address"
            if kind == "calculate" and len(self.numbers) < 2:
                return "Needs two distinct readable numeric fields"
        return None

    def menu(self, kind: str) -> dict:
        if kind == "search":
            return {
                "service_id": list(self.search_services),
                "subject_entity": self.subjects,
            }
        return {
            "service_id": list(self.sends),
            "value_field": self.numbers
            if kind == "calculate"
            else self.text + self.numbers,
            "recipient_field": self.recipients,
            **({"operand_field": self.numbers} if kind == "calculate" else {}),
        }


@dataclass(frozen=True)
class BehaviorRequest:
    world: PlanningContracts
    operations: Operations
    behavior: Behavior
    plan_id: str
    family_id: str
    process_id: str | None
    previous: list[TaskPlan]


class BusinessProposal(ContractModel):
    goal: NonBlankText
    public_clues: NonBlankText
    starting_facts: NonBlankText
    success_condition: NonBlankText
    business_process_id: NonBlankText
    _family: TaskFamilySpec = PrivateAttr()

    @model_validator(mode="after")
    def check_goal(self, info: ValidationInfo) -> Self:
        req: BehaviorRequest = info.context
        if req.process_id and self.business_process_id != req.process_id:
            raise ValueError(
                f"Choose this family's business_process_id {req.process_id!r}"
            )
        if "{" in self.goal or "}" in self.goal:
            raise ValueError("Write the goal in plain language without placeholders")
        if any(
            self.goal == p.instruction_template.splitlines()[0] for p in req.previous
        ):
            raise ValueError("This business goal already appears in the family")
        return self

    def bind_family(
        self,
        req: BehaviorRequest,
        plan: TaskPlan,
        entities: list[str],
        services: list[str],
    ) -> None:
        family = TaskFamilySpec(
            id=req.family_id,
            description=self.goal,
            business_process_id=self.business_process_id,
            required_services=services,
            required_entities=entities,
            required_capabilities=plan.target_capabilities,
            reasoning_dimensions=[req.behavior.id],
            state_requirement_templates=[self.starting_facts],
            outcome_intents=[self.success_condition],
            plans=[plan],
        )
        check_family(req.world, family)
        check_plan(req.world, family, plan)
        self._family = family


class GeneralBehaviorProposal(BusinessProposal):
    records: dict[FieldName, EntityName] = Field(default_factory=dict)
    public_record_roles: list[FieldName] = Field(default_factory=list)
    required_tool_ids: Annotated[list[NonBlankText], Field(min_length=1)]
    additional_tool_ids: list[NonBlankText] = Field(default_factory=list)

    @model_validator(mode="after")
    def bind(self, info: ValidationInfo) -> Self:
        req: BehaviorRequest = info.context
        tools = {tool.id: tool for tool in req.world.catalog.tools}
        selected = [*self.required_tool_ids, *self.additional_tool_ids]
        if unknown := set(selected) - tools.keys():
            raise ValueError(
                f"Choose tool IDs from the approved catalog. Unknown: {sorted(unknown)}"
            )
        scoped = [tools[name] for name in selected]
        entities = sorted(
            {
                *self.records.values(),
                *(tool.entity for tool in scoped if isinstance(tool, DomainToolSpec)),
            }
        )
        services = sorted(
            {tool.service_id for tool in scoped if isinstance(tool, ProviderToolSpec)}
        )
        plan = TaskPlan(
            id=req.plan_id,
            behavior_id=req.behavior.id,
            behavior_kind="general",
            behavior_guidance=req.behavior.guidance,
            public_record_roles=self.public_record_roles,
            public_clues=self.public_clues,
            starting_facts=self.starting_facts,
            success_condition=self.success_condition,
            instruction_template=self.goal,
            bindings_required=[],
            target_capabilities=[req.behavior.id],
            difficulty_target="easy",
            initial_conditions=[
                RecordPresent(type="record_present", role=role, entity=entity)
                for role, entity in self.records.items()
            ],
            required_tool_ids=self.required_tool_ids,
            allowed_tool_ids=selected,
            outcome_intents=[],
        )
        self.bind_family(req, plan, entities, services)
        return self


class BehaviorProposal(BusinessProposal):
    service_id: NonBlankText
    recipient_field: str | None = None
    value_field: str | None = None
    operation: ArithmeticOperation | None = None
    operand_field: str | None = None
    subject_entity: str | None = None
    reply_text: NonBlankText | None = None

    @model_validator(mode="after")
    def bind(self, info: ValidationInfo) -> Self:
        req: BehaviorRequest = info.context
        behavior, ops = req.behavior, req.operations
        menu = ops.menu(behavior.kind)
        for name, options in menu.items():
            if getattr(self, name) not in options:
                raise ValueError(f"Choose {name} from {options}")
        evidence = []
        search = behavior.kind == "search"
        if search:
            if not self.reply_text or any(
                (
                    self.value_field,
                    self.operation,
                    self.operand_field,
                    self.recipient_field,
                )
            ):
                raise ValueError(
                    "For search choose a reply_text and subject_entity, with no value or recipient fields or calculation"
                )
            if self.reply_text.casefold() in self.goal.casefold():
                raise ValueError(
                    "Keep the acknowledgement out of the draft search goal; it is rendered separately"
                )
            entities = [self.subject_entity]
            email_role = "request_email"
            evidence.append(
                EvidencePresent(
                    type="evidence_present",
                    role=email_role,
                    service_id=self.service_id,
                    subject_role=self.subject_entity,
                    description=self.public_clues,
                )
            )
            response = ResponseSent(
                type="response_sent",
                service_id=self.service_id,
                reply_to_role=email_role,
                recipient=ValueSource(role=email_role, field="sender"),
                value_from=ValueSource(role=email_role, field="content"),
                reply_text=self.reply_text,
            )
            tools = ops.search_services[self.service_id]
        else:
            calculation = behavior.kind == "calculate"
            if (self.operation is not None) != calculation or (
                self.operand_field is not None
            ) != calculation:
                raise ValueError(
                    "Specify an operation and operand_field only for calculate"
                )
            if self.subject_entity or self.reply_text:
                raise ValueError("Only search takes a subject_entity and reply_text")
            if self.value_field in (self.recipient_field, self.operand_field):
                raise ValueError(
                    "Choose distinct fields for the reported fact, recipient and second operand"
                )
            fields = [self.value_field, self.recipient_field]
            if calculation:
                fields.append(self.operand_field)
            sources = {}
            for key in fields:
                entity, name = key.split(".")
                sources[key] = ValueSource(role=entity, field=name)
            entities = list(dict.fromkeys(source.role for source in sources.values()))
            response = ResponseSent(
                type="response_sent",
                service_id=self.service_id,
                value_from=sources[self.value_field],
                recipient=sources[self.recipient_field],
                calculation=Calculation(
                    operation=self.operation, operand=sources[self.operand_field]
                )
                if calculation
                else None,
                body_match="standalone",
            )
            readers = [set(ops.readers[key]) for key in fields]
            tools = [ops.sends[self.service_id], *essential_readers(readers)]
        records = [
            RecordPresent(
                type="record_present",
                role=entity,
                entity=entity,
                references={
                    key: field.target
                    for key, field in req.world.domain.entities[entity].fields.items()
                    if isinstance(field, ReferenceField)
                    and field.target in entities
                    and field.target != entity
                },
            )
            for entity in entities
        ]
        initial = [*records, *evidence]
        plan = TaskPlan(
            id=req.plan_id,
            behavior_id=behavior.id,
            behavior_kind=behavior.kind,
            public_clues=self.public_clues,
            starting_facts=self.starting_facts,
            success_condition=self.success_condition,
            instruction_template=self.goal
            if search
            else public_instruction(self.goal, response, records, {}),
            bindings_required=[]
            if search
            else [f"{record.role}_id" for record in records],
            target_capabilities=[
                behavior.kind,
                "reply_in_original_thread" if search else "send_new_email",
            ],
            difficulty_target="easy",
            initial_conditions=initial,
            required_tool_ids=sorted(tools),
            allowed_tool_ids=sorted(tools),
            outcome_intents=[
                response,
                Unchanged(type="unchanged", scope="unrelated_records"),
            ],
        )
        self.bind_family(req, plan, entities, [self.service_id])
        return self


def _merge_family(family: TaskFamilySpec, addition: TaskFamilySpec) -> None:
    for name in (
        "required_entities",
        "required_services",
        "required_capabilities",
        "reasoning_dimensions",
        "state_requirement_templates",
        "outcome_intents",
    ):
        setattr(
            family,
            name,
            list(dict.fromkeys([*getattr(family, name), *getattr(addition, name)])),
        )
    family.plans.extend(addition.plans)


def general_menu(world: PlanningContracts) -> dict:
    return {
        "domain": world.domain.model_dump(mode="json"),
        "apps": {service.id: service.app for service in world.services.services},
        "tools": {
            tool.id: {
                "description": tool.description.splitlines()[0],
                "inputs": list(tool.parameters.get("properties", {})),
                "required_inputs": tool.parameters.get("required", []),
                **(
                    {
                        "entity": tool.entity,
                        "returns": list(tool.returns.get("properties", {})),
                    }
                    if isinstance(tool, DomainToolSpec)
                    else {"service": tool.service_id}
                ),
            }
            for tool in world.catalog.tools
        },
    }


async def generate_behavior_plans(
    world: PlanningContracts,
    settings: TaskSettings,
    model: ModelSettings,
    generator: StructuredGenerator,
    report: TaskPlanReport,
    progress: StageProgress,
    seed: int,
    *,
    config_dir: Path = Path("."),
) -> tuple[TaskPlans, dict[str, str]]:
    catalog_path = (
        config_dir / settings.behavior_catalog if settings.behavior_catalog else None
    )
    behaviors = enabled_behaviors(settings.behaviors, catalog_path)
    ops = Operations.from_world(world)
    general = (
        general_menu(world) if any(b.kind == "general" for b in behaviors) else None
    )
    feasible = []
    for behavior in behaviors:
        if behavior.kind == "general":
            reason = (
                None
                if general["tools"]
                else "Needs a public tool for discovering task evidence"
            )
        else:
            reason = ops.unsupported(behavior.kind)
        if (
            behavior.kind == "search"
            and world.company.scale
            and world.company.scale.historical_days == 0
        ):
            reason = "Needs a nonzero history window for earlier and later emails"
        if reason:
            report.unsupported_behaviors[behavior.id] = reason
        else:
            feasible.append(behavior)
    if not feasible:
        raise ValueError(
            f"No feasible enabled behaviors: {report.unsupported_behaviors}"
        )
    versions = {}
    families = {}

    async def propose(family_index: int, plan_index: int) -> TaskFamilySpec | None:
        slot = plan_index * settings.families + family_index
        behavior = feasible[slot % len(feasible)]
        family = families.get(family_index)
        request = BehaviorRequest(
            world,
            ops,
            behavior,
            f"{behavior.id}_{slot + 1:03}",
            f"family_{family_index + 1:03}",
            family.business_process_id if family else None,
            family.plans if family else [],
        )
        general_plan = behavior.kind == "general"
        response_model = GeneralBehaviorProposal if general_plan else BehaviorProposal
        prompt = render_prompt(
            __package__,
            "behavior.jinja2",
            response_model=response_model,
            context={
                "company": world.company.model_dump(mode="json"),
                "behavior_id": behavior.id,
                "behavior_kind": behavior.kind,
                "guidance": behavior.guidance,
                "selection": {b.id: b.description for b in feasible},
                "menu": general if general_plan else ops.menu(behavior.kind),
                "target_workflows": settings.target_workflows,
                "target_capabilities": settings.target_capabilities,
                "previous": [
                    p.instruction_template.splitlines()[0] for p in request.previous
                ],
                "process_id": request.process_id,
                "seed": seed,
                "slot": slot + 1,
            },
        )
        versions["behaviors"] = prompt.revision
        with progress(f"planning {request.plan_id}"):
            user_prompt = prompt.user
            for _ in range(2):
                report.attempted += 1
                try:
                    proposal = await generator.generate(
                        system_prompt=prompt.system,
                        user_prompt=user_prompt,
                        response_model=response_model,
                        settings=model,
                        validation_context=request,
                    )
                except InvalidModelResponse as error:
                    report.rejected += 1
                    report.rejections.append(
                        PlanRejection(
                            family_id=request.family_id,
                            plan_id=request.plan_id,
                            reason=str(error),
                        )
                    )
                    user_prompt = f"{prompt.user}\nPropose a different task. Previous rejection: {error}"
                else:
                    return proposal._family
        report.warnings.append(f"No valid proposal for behavior slot {request.plan_id}")
        return None

    for plan_index in range(settings.plans_per_family):
        for group in batched(range(settings.families), settings.max_concurrency):
            results = await gather_batch(
                [propose(index, plan_index) for index in group]
            )
            for index, addition in zip(group, results, strict=True):
                if addition is None:
                    continue
                if index in families:
                    _merge_family(families[index], addition)
                else:
                    families[index] = addition
                report.accepted += 1
    if not families:
        raise ValueError(
            f"No behavior plan passed validation. First rejection: {report.rejections[0].reason}"
        )
    return TaskPlans(families=[families[index] for index in sorted(families)]), versions
