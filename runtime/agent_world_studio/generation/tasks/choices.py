"""Compile model-selected operations and source fields into a pinned plan."""

from dataclasses import dataclass

from pydantic import Field

from ...models import (
    ContractModel,
    DomainField,
    DomainToolSpec,
    NonBlankText,
    ProviderToolSpec,
    ReferenceField,
)
from ...task_plans import (
    WriteIntent,
    ArithmeticOperation,
    Calculation,
    EmailBodyMatch,
    EvidencePresent,
    FieldChanged,
    InitialStateCheck,
    RecordPresent,
    RecordCreated,
    ResponseSent,
    SlackPosted,
    TaskFamilyDraft,
    TaskPlan,
    Unchanged,
    ValueCondition,
    ValueSource,
)
from .capabilities import PlanningContracts, ToolCapabilities, essential_readers


class BranchChoice(ContractModel):
    source: str
    equals: str | int | bool
    otherwise: str


class CalculationChoice(ContractModel):
    operation: ArithmeticOperation
    operand: str


class WriteChoice(ContractModel):
    action: str
    value_from: str
    fields_from: dict[str, str] = Field(default_factory=dict)
    calculation: CalculationChoice | None = None
    recipient_from: str | None = None
    body_match: EmailBodyMatch | None = None
    condition: BranchChoice | None = None


class PlanChoice(WriteChoice):
    goal: NonBlankText
    initial_state_checks: list[InitialStateCheck]
    then: list[WriteChoice] = Field(default_factory=list)
    evidence_subjects: dict[str, str] = Field(default_factory=dict)
    additional_tool_ids: list[str] = Field(default_factory=list)
    policy_ids: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ReadChoice:
    source: ValueSource
    tools: list[str]
    kind: str
    domain_field: DomainField | None = None


@dataclass(frozen=True)
class ActionChoice:
    kind: str
    target: str
    field: str | None
    tool: str
    channel_role: str | None = None


def public_instruction(
    goal: str,
    effect: WriteIntent,
    initial: list[RecordPresent | EvidencePresent],
    evidence_apps: dict[str, str],
    additional: tuple[WriteIntent, ...] = (),
) -> str:
    labels = {}
    locators = []
    for item in initial:
        if isinstance(item, RecordPresent):
            label = f"{item.entity.replace('_', ' ')} record"
            locator = f"{label.capitalize()} ID"
        else:
            app = evidence_apps[item.role]
            which = "Alternate" if item.role.endswith("_alternate") else "Primary"
            label = f"{which.lower()} {'Gmail message' if app == 'gmail' else 'Slack message'}"
            locator = f"{label[0].upper() + label[1:]} {'ID' if app == 'gmail' else 'channel ID'}"
        labels[item.role] = label
        locators.append(f"{locator}: {{{{ {item.role}_id }}}}")

    def source_name(source: ValueSource) -> str:
        field = source.field.replace("_", " ")
        if source.role in evidence_apps:
            field = {"sender": "sender address", "content": "message text"}[
                source.field
            ]
        return f"the {field} of the {labels[source.role]}"

    def describe_write(effect: WriteIntent) -> str:
        if isinstance(effect, FieldChanged):
            destination = source_name(ValueSource(role=effect.role, field=effect.field))
            instruction = f"Set {destination} to"
        elif isinstance(effect, RecordCreated):
            instruction = f"Create one new {effect.entity.replace('_', ' ')} record. Set its {effect.field.replace('_', ' ')} to"
        elif isinstance(effect, SlackPosted):
            target = labels[effect.channel_role]
            instruction = (
                f"Reply in the thread of the {target}"
                if effect.in_thread
                else f"Post a new top-level message in the channel containing the {target}"
            )
            instruction += ". Set the message text to"
        else:
            if effect.reply_to_role:
                instruction = f"Reply in the existing thread of the {labels[effect.reply_to_role]}."
            else:
                instruction = f"Send an email to {source_name(effect.recipient)}."
            if effect.body_match == "standalone":
                instruction += " Write the answer on its own, using"
            else:
                instruction += " Set the entire message body to"

        def expression(source: ValueSource) -> str:
            if calc := effect.calculation:
                operator = {
                    "add": "plus",
                    "subtract": "minus",
                    "multiply": "multiplied by",
                }[calc.operation]
                return f"{source_name(source)} {operator} {source_name(calc.operand)}"
            return source_name(source)

        instruction += f" the exact value of {expression(effect.value_from)}"
        if branch := effect.condition:
            instruction += f" when {source_name(branch.source)} equals {branch.equals!r}. Otherwise use {expression(branch.otherwise)}"
        if effect.calculation:
            instruction += ". Write the result as a plain decimal without units or trailing fractional zeros"
        if isinstance(effect, RecordCreated):
            for field, source in effect.fields_from.items():
                instruction += (
                    f". Set its {field.replace('_', ' ')} to {source_name(source)}"
                )
            instruction += ". Leave other fields empty"
        if isinstance(effect, ResponseSent) and effect.body_match == "standalone":
            instruction += ". You may include a greeting and sign-off on separate lines"
        return instruction + "."

    steps = [describe_write(item) for item in (effect, *additional)]
    if additional:
        steps.insert(0, "Use the starting values for the following steps.")
    steps[-1] += " Preserve unrelated records."
    return "\n".join([goal, *steps, *locators])


class FamilyMenu:
    def __init__(self, world: PlanningContracts, family: TaskFamilyDraft) -> None:
        self.records: list[RecordPresent] = []
        self.evidence: dict[str, str] = {}
        self.evidence_apps: dict[str, str] = {}
        self.policies = [p for p in world.company.policies if p.enforcement is not None]
        self.reads: dict[str, ReadChoice] = {}
        self.actions: dict[str, ActionChoice] = {}
        self.creation_inputs: dict[str, dict] = {}
        catalog = world.catalog.tools
        tools = ToolCapabilities(catalog)
        entities = world.domain.entities
        labels = {
            name: f"record_{i}"
            for i, name in enumerate(family.required_entities, start=1)
        }
        for name, role in labels.items():
            fields = entities[name].fields
            refs = {
                key: labels[f.target]
                for key, f in fields.items()
                if isinstance(f, ReferenceField)
                and f.target in labels
                and f.target != name
            }
            self.records.append(
                RecordPresent(
                    type="record_present", role=role, entity=name, references=refs
                )
            )
            for key, field in fields.items():
                if ids := tools.read_field(name, key):
                    self.reads[f"{role}.{key}"] = ReadChoice(
                        ValueSource(role=role, field=key), ids, field.type, field
                    )
                if ids := tools.update_field(name, key):
                    self.actions[f"update_{role}.{key}"] = ActionChoice(
                        "update", role, key, ids[0]
                    )
            for tool_id, schema in tools.creation_schemas(name).items():
                for key in schema["properties"]:
                    if fields[key].type == "string":
                        choice_id = f"create_{tool_id}.{key}"
                        self.creation_inputs[choice_id] = {
                            "fields": {
                                field: fields[field].model_dump(mode="json")
                                for field in schema["properties"]
                                if field != key
                            },
                            "required": [
                                field
                                for field in schema.get("required", [])
                                if field != key
                            ],
                        }
                        self.actions[choice_id] = ActionChoice(
                            "create", name, key, tool_id
                        )
            if ids := tools.read_field(name, "id"):
                self.reads[f"{role}.id"] = ReadChoice(
                    ValueSource(role=role, field="id"), ids, "string"
                )

        service_map = {service.id: service for service in world.services.services}
        for n, service_id in enumerate(family.required_services, start=1):
            service = service_map[service_id]
            evidence_reads = tools.read_evidence(service_id)
            if service.app in {"gmail", "slack"} and evidence_reads:
                for suffix in ("primary", "alternate"):
                    role = f"{service.app}_{n}_{suffix}"
                    self.evidence[role] = service_id
                    self.evidence_apps[role] = service.app
                    if service.app == "slack":
                        for threaded, kind in [
                            (False, "post_slack"),
                            (True, "reply_slack"),
                        ]:
                            if writers := tools.post_slack(
                                service_id, threaded=threaded
                            ):
                                self.actions[f"{kind}_{n}_{suffix}"] = ActionChoice(
                                    kind, service_id, None, writers[0], role
                                )
                    fields = (
                        ["content", "sender"] if service.app == "gmail" else ["content"]
                    )
                    for key in fields:
                        self.reads[f"{role}.{key}"] = ReadChoice(
                            ValueSource(role=role, field=key),
                            evidence_reads,
                            "string",
                        )
            if ids := tools.send_email(service_id):
                self.actions[f"send_email_{n}"] = ActionChoice(
                    "send", service_id, None, ids[0]
                )
            if ids := tools.reply_email(service_id):
                self.actions[f"reply_email_{n}"] = ActionChoice(
                    "reply", service_id, None, ids[0]
                )
        if not self.actions:
            raise ValueError(
                f"Family {family.id!r} has no supported write action on its required services/entities"
            )
        if not any(
            r.kind in {"string", "enum", "integer", "number"}
            for r in self.reads.values()
        ):
            raise ValueError(
                f"Family {family.id!r} has no readable text or numeric source"
            )
        self.optional_tools = {
            t.id
            for t in catalog
            if (
                isinstance(t, DomainToolSpec)
                and t.entity in family.required_entities
                and "changes" not in t.parameters.get("properties", {})
                and "values" not in t.parameters.get("properties", {})
            )
            or (
                isinstance(t, ProviderToolSpec)
                and t.service_id in family.required_services
                and t.native_name
                in {
                    "gmail_get_email_by_id",
                    "gmail_list_emails",
                    "gmail_find_email",
                    "slack_get_channel_messages",
                    "slack_list_channel_messages",
                    "slack_find_message",
                    "slack_get_message",
                }
            )
        }

    def describe(self) -> dict:
        return {
            "records": {r.role: r.entity for r in self.records},
            "evidence": self.evidence,
            "actions": {
                key: {
                    "kind": a.kind,
                    "target": a.target,
                    "field": a.field,
                    **({"channel_role": a.channel_role} if a.channel_role else {}),
                    **(
                        {"creation_inputs": self.creation_inputs[key]}
                        if key in self.creation_inputs
                        else {}
                    ),
                }
                for key, a in self.actions.items()
            },
            "sources": {
                key: r.domain_field.model_dump(exclude_none=True)
                if r.domain_field
                else {"type": r.kind}
                for key, r in self.reads.items()
            },
            "optional_tools": sorted(self.optional_tools),
            "policies": [p.model_dump() for p in self.policies],
        }

    def compile(self, choice: PlanChoice, plan_id: str) -> TaskPlan:
        if "{{" in choice.goal or "{%" in choice.goal:
            raise ValueError(
                "Write a short business goal without placeholders; locators are supplied automatically"
            )
        required = set()
        read_choices: list[set[str]] = []
        used_evidence = set()
        read_stores: set[str] = set()

        def read(key: str) -> ValueSource:
            if key not in self.reads:
                raise ValueError(
                    f"Unknown source {key!r}. Choose one exact key from {list(self.reads)}"
                )
            item = self.reads[key]
            read_choices.append(set(item.tools))
            if item.source.role in self.evidence:
                used_evidence.add(item.source.role)
                read_stores.add(self.evidence[item.source.role])
            else:
                read_stores.add("business_records")
            return item.source

        def compile_write(choice: WriteChoice) -> WriteIntent:
            if choice.action not in self.actions:
                raise ValueError(f"Choose action from {list(self.actions)}")
            action = self.actions[choice.action]
            if choice.fields_from and action.kind != "create":
                raise ValueError("fields_from applies only to a record creation")
            required.add(action.tool)
            value = read(choice.value_from)
            calculation = None
            if calc := choice.calculation:
                calculation = Calculation(
                    operation=calc.operation, operand=read(calc.operand)
                )
            condition = None
            if branch := choice.condition:
                source = read(branch.source)
                condition = ValueCondition(
                    source=source,
                    equals=branch.equals,
                    otherwise=read(branch.otherwise),
                )
            if action.kind == "update":
                if choice.recipient_from is not None:
                    raise ValueError("An update has no recipient_from")
                if choice.body_match is not None:
                    raise ValueError("body_match applies only to email actions")
                effect = FieldChanged(
                    type="field_changed",
                    role=action.target,
                    field=action.field,
                    value_from=value,
                    calculation=calculation,
                    condition=condition,
                )
            elif action.kind == "create":
                if choice.recipient_from is not None or choice.body_match is not None:
                    raise ValueError(
                        "A new business record has no recipient or email grading mode"
                    )
                effect = RecordCreated(
                    type="record_created",
                    entity=action.target,
                    field=action.field,
                    value_from=value,
                    fields_from={
                        key: read(item) for key, item in choice.fields_from.items()
                    },
                    condition=condition,
                    calculation=calculation,
                )
            elif action.channel_role is not None:
                if choice.recipient_from or choice.body_match:
                    raise ValueError(
                        "Slack destinations are selected by the action's channel role"
                    )
                read(f"{action.channel_role}.content")
                effect = SlackPosted(
                    type="slack_posted",
                    service_id=action.target,
                    channel_role=action.channel_role,
                    in_thread=action.kind == "reply_slack",
                    value_from=value,
                    condition=condition,
                    calculation=calculation,
                )
            else:
                if not choice.recipient_from:
                    raise ValueError(
                        "Email requires recipient_from, such as a seeded Gmail sender"
                    )
                recipient = read(choice.recipient_from)
                effect = ResponseSent(
                    type="response_sent",
                    service_id=action.target,
                    recipient=recipient,
                    body_match=choice.body_match or "standalone",
                    reply_to_role=recipient.role if action.kind == "reply" else None,
                    value_from=value,
                    calculation=calculation,
                    condition=condition,
                )
            return effect

        writes = [choice, *choice.then]
        effects = [compile_write(item) for item in writes]
        if unexpected := set(choice.additional_tool_ids) - self.optional_tools:
            raise ValueError(f"Unknown additional tools {sorted(unexpected)}")
        required.update(essential_readers(read_choices))
        record_roles = {r.role for r in self.records}
        if choice.evidence_subjects.keys() - used_evidence:
            raise ValueError("Declare subjects only for evidence used by the plan")
        initial: list[RecordPresent | EvidencePresent] = list(self.records)
        for role in sorted(used_evidence):
            subject = choice.evidence_subjects.get(role)
            if subject is None and len(self.records) == 1:
                subject = self.records[0].role
            if subject not in record_roles:
                raise ValueError(
                    f"Choose an evidence_subjects record for {role} from {sorted(record_roles)}"
                )
            initial.append(
                EvidencePresent(
                    type="evidence_present",
                    role=role,
                    service_id=self.evidence[role],
                    subject_role=subject,
                    description=f"{role.rsplit('_', 1)[1].capitalize()} {self.evidence_apps[role]} evidence for {choice.goal}",
                )
            )
        capabilities = {
            "update": "update_business_field",
            "create": "create_business_record",
            "send": "send_new_email",
            "reply": "reply_in_original_thread",
            "post_slack": "post_slack_message",
            "reply_slack": "reply_in_slack_thread",
        }
        targets = list(
            dict.fromkeys(
                capabilities[self.actions[item.action].kind] for item in writes
            )
        )
        if choice.then:
            targets.append("multiple_writes")
        if any(step.calculation for step in effects):
            targets.append("arithmetic")
        if "business_records" in read_stores:
            targets.append("read_business_fields")
        if used_evidence:
            targets.append("read_provider_evidence")
        if len(read_stores) > 1:
            targets.append("cross_service_retrieval")
        conditional = any(item.condition for item in effects)
        if conditional:
            targets.append("conditional_reasoning")
        return TaskPlan(
            id=plan_id,
            instruction_template=public_instruction(
                choice.goal, effects[0], initial, self.evidence_apps, tuple(effects[1:])
            ),
            bindings_required=[f"{r.role}_id" for r in initial],
            policy_ids=choice.policy_ids,
            target_capabilities=targets,
            difficulty_target="hard"
            if choice.then
            else "medium"
            if conditional or used_evidence
            else "easy",
            initial_conditions=initial,
            initial_state_checks=choice.initial_state_checks,
            required_tool_ids=sorted(required),
            allowed_tool_ids=sorted(required | set(choice.additional_tool_ids)),
            outcome_intents=[
                *effects,
                Unchanged(type="unchanged", scope="unrelated_records"),
            ],
        )
