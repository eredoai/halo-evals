"""Static task feasibility against one runtime-validated world revision."""

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from ...artifacts import artifact_revision
from ...initial_state import validate_initial_state_checks
from ...models import (
    DomainField,
    DomainToolSpec,
    EnumField,
    PolicySpec,
    ProviderToolSpec,
    ReferenceField,
    ScalarField,
)
from ...runtime.domain_store import valid_seed_value
from ...runtime.world import WorldDefinition, load_world
from ...task_plans import (
    WriteIntent,
    EvidencePresent,
    FieldChanged,
    RecordPresent,
    RecordCreated,
    ResponseSent,
    SlackPosted,
    TaskFamilyDraft,
    TaskPlan,
    TaskPlanManifest,
    TaskPlanReport,
    TaskPlans,
    ValueSource,
)
from .capabilities import PlanningContracts, ToolCapabilities

_PLACEHOLDER = re.compile(r"\{\{\s*([a-z][a-z0-9_]*)\s*\}\}")


def require_runtime_validation(world: WorldDefinition) -> None:
    if world.manifest.status != "passed":
        raise ValueError("Task plans require a world that passed runtime validation")


def _require_known(names: list[str], available: set[str], label: str) -> None:
    missing = sorted(set(names) - available)
    if missing:
        raise ValueError(f"Unknown {label}: {', '.join(missing)}")


def resolve_policies(
    world: PlanningContracts | WorldDefinition, plan: TaskPlan
) -> list[PolicySpec]:
    policies = {p.id: p for p in world.company.policies}
    _require_known(plan.policy_ids, set(policies), "policies")
    selected = [policies[name] for name in plan.policy_ids]
    for policy in selected:
        if policy.enforcement != "reply_in_original_thread":
            raise ValueError(
                f"Policy {policy.id!r} has no supported deterministic enforcement"
            )
        if not any(
            isinstance(i, ResponseSent) and i.reply_to_role
            for i in plan.outcome_intents
        ):
            raise ValueError(
                f"Policy {policy.id!r} requires a response in the original email thread"
            )
    return selected


def check_family(world: PlanningContracts, family: TaskFamilyDraft) -> None:
    _require_known(
        [family.business_process_id],
        {p.id for p in world.company.business_processes},
        "business processes",
    )
    _require_known(family.required_entities, set(world.domain.entities), "entities")
    _require_known(
        family.required_services, {s.id for s in world.services.services}, "services"
    )


def can_branch_on(field: DomainField) -> bool:
    if isinstance(field, EnumField):
        return len(field.values) >= 2
    return field.type in {"string", "integer", "boolean"}


def check_plan(
    world: PlanningContracts, family: TaskFamilyDraft, plan: TaskPlan
) -> None:
    domain = world.domain
    services = {s.id: s for s in world.services.services}
    catalog = {tool.id: tool for tool in world.catalog.tools}
    _require_known(plan.allowed_tool_ids, set(catalog), "allowed tools")
    resolve_policies(world, plan)
    tools = ToolCapabilities([catalog[name] for name in plan.required_tool_ids])
    operations: list[set[str]] = []
    used_evidence: set[str] = set()
    records = {
        c.role: c for c in plan.initial_conditions if isinstance(c, RecordPresent)
    }
    evidence = {
        c.role: c for c in plan.initial_conditions if isinstance(c, EvidencePresent)
    }
    _require_known(
        [r.entity for r in records.values()], set(domain.entities), "entities"
    )
    validate_initial_state_checks(plan, domain)
    record_entities = {r.entity for r in records.values()}
    if plan.behavior_kind:
        _require_known(
            sorted(record_entities), set(family.required_entities), "family entities"
        )
    else:
        _require_known(
            family.required_entities,
            record_entities,
            "required family entities in plan",
        )

    bindings = set(_PLACEHOLDER.findall(plan.instruction_template))
    plain = _PLACEHOLDER.sub("", plan.instruction_template)
    if any(token in plain for token in ("{{", "}}", "{%", "{#")):
        raise ValueError(
            "Task instructions only support simple {{ role_id }} placeholders"
        )
    if bindings != set(plan.bindings_required):
        raise ValueError(
            "bindings_required must match the placeholders used in instruction_template"
        )
    _require_known(
        plan.bindings_required,
        {f"{r}_id" for r in records.keys() | evidence.keys()},
        "public role bindings",
    )

    for r in records.values():
        for name, role in r.references.items():
            field = domain.entities[r.entity].fields.get(name)
            target = records.get(role)
            if (
                not isinstance(field, ReferenceField)
                or target is None
                or field.target != target.entity
            ):
                raise ValueError(f"Invalid reference {r.role}.{name} to role {role!r}")

    if plan.behavior_kind == "general":
        scoped = [catalog[name] for name in plan.allowed_tool_ids]
        tool_entities = {
            tool.entity for tool in scoped if isinstance(tool, DomainToolSpec)
        }
        tool_services = {
            tool.service_id for tool in scoped if isinstance(tool, ProviderToolSpec)
        }
        _require_known(sorted(tool_entities), set(domain.entities), "tool entities")
        _require_known(
            sorted(tool_entities), set(family.required_entities), "family entities"
        )
        _require_known(sorted(tool_services), set(services), "tool services")
        _require_known(
            sorted(tool_services), set(family.required_services), "family services"
        )
        if plan.bindings_required or evidence or plan.writes:
            raise ValueError(
                "General plans resolve the public request and executable outcomes after population"
            )
        public_entities = {records[role].entity for role in plan.public_record_roles}
        if missing := record_entities - tool_entities - public_entities:
            if not tool_services:
                raise ValueError(
                    f"No scoped tool can expose record evidence for {sorted(missing)}"
                )
        if (
            not tool_services
            and not public_entities
            and all("id" in tool.parameters.get("required", []) for tool in scoped)
        ):
            raise ValueError(
                "A by-ID-only tool scope needs a public record role or a discovery tool"
            )
        return

    def require_service(service_id: str, apps: set[str]) -> str:
        service = services.get(service_id)
        if service is None or service.app not in apps:
            raise ValueError(f"No supported application for service {service_id!r}")
        seed_schema = world.services.provider_seed_schema or {}
        properties = seed_schema.get("properties", {})
        if not service.seed_schema and (
            not isinstance(properties, dict) or service.app not in properties
        ):
            raise ValueError(f"Missing provider seeding contract for {service_id!r}")
        return service.app

    used_services = {e.service_id for e in evidence.values()}
    for item in evidence.values():
        require_service(item.service_id, {"gmail", "slack"})
        _require_known([item.subject_role], set(records), "evidence subject roles")
        if not tools.read_evidence(item.service_id):
            raise ValueError(
                f"Missing required evidence read tool for {item.service_id!r}"
            )

    def source_field(source: ValueSource) -> DomainField:
        if (record := records.get(source.role)) is not None:
            field = domain.entities[record.entity].fields.get(source.field)
            if source.field == "id":
                field = ScalarField(type="string", required=True)
            choices = tools.read_field(record.entity, source.field)
            if field is None or not choices:
                raise ValueError(
                    f"Missing readable field or required get tool for {record.entity}.{source.field}"
                )
            operations.append(set(choices))
            return field
        if (item := evidence.get(source.role)) is not None:
            supported = (
                {"content", "sender"}
                if services[item.service_id].app == "gmail"
                else {"content"}
            )
            _require_known([source.field], supported, "evidence fields")
            operations.append(set(tools.read_evidence(item.service_id)))
            used_evidence.add(item.role)
            return ScalarField(type="string", required=True)
        raise ValueError(f"Unknown value source role {source.role!r}")

    def require_text(source: ValueSource) -> None:
        if source_field(source).type not in {"string", "enum"}:
            raise ValueError(f"Expected a text value at {source.role}.{source.field}")

    actions = plan.writes
    if not actions:
        raise ValueError("Each plan needs a substantive write outcome")
    if plan.behavior_kind:
        if (
            len(actions) != 1
            or not isinstance(actions[0], ResponseSent)
            or actions[0].condition is not None
        ):
            raise ValueError("Behavior plans require one unconditional email outcome")
        response = actions[0]
        if plan.behavior_kind == "search":
            searches = tools.search_email(response.service_id)
            if (
                not searches
                or not response.reply_to_role
                or not response.reply_text
                or plan.bindings_required
                or response.calculation
                or response.value_from
                != ValueSource(role=response.reply_to_role, field="content")
            ):
                raise ValueError(
                    "Thread search requires public clues, a scoped search tool, and a fixed reply to the selected email"
                )
            operations.append(set(searches))
        elif (
            response.reply_to_role
            or response.recipient.role not in records
            or response.value_from.role not in records
            or (response.calculation is not None) != (plan.behavior_kind == "calculate")
            or (
                response.calculation
                and (
                    response.calculation.operand == response.value_from
                    or response.calculation.operand.role not in records
                )
            )
        ):
            raise ValueError(
                "Lookup and calculation require a record value and a new email; calculation requires two distinct numeric fields"
            )
    if sum(action.condition is not None for action in actions) > 1:
        raise ValueError("Only one decision can vary across a plan's scenario variants")
    destinations = [
        (action.role, action.field)
        for action in actions
        if isinstance(action, FieldChanged)
    ]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Each target field must have one final value")
    if (
        plan.policy_ids
        and sum(
            isinstance(action, ResponseSent) and action.reply_to_role is not None
            for action in actions
        )
        > 1
    ):
        raise ValueError("A thread policy needs one unambiguous reply target")
    for action in actions:
        value_sources = [action.value_from]
        if action.condition:
            condition = action.condition
            if condition.source.role not in records:
                raise ValueError("A branch condition must read a business record field")
            field = source_field(condition.source)
            if not can_branch_on(field) or not valid_seed_value(
                field, condition.equals
            ):
                raise ValueError(
                    "Branch test value is incompatible with its source field"
                )
            if action.value_from == condition.otherwise:
                raise ValueError("Both conditional branches select the same source")
            value_sources.append(condition.otherwise)
        if calc := action.calculation:
            for value in [*value_sources, calc.operand]:
                if source_field(value).type not in {"number", "integer"}:
                    raise ValueError(
                        f"Arithmetic needs a numeric field at {value.role}.{value.field}"
                    )
        else:
            for value in value_sources:
                if plan.behavior_kind == "direct_lookup":
                    if source_field(value).type not in {
                        "string",
                        "enum",
                        "number",
                        "integer",
                    }:
                        raise ValueError(
                            "Direct lookup requires a readable text, enum or numeric field"
                        )
                else:
                    require_text(value)
        if isinstance(action, FieldChanged):
            target = records.get(action.role)
            if target is None or action.field not in domain.writable_fields.get(
                target.entity, []
            ):
                raise ValueError(
                    f"Unsupported writable field {action.role}.{action.field}"
                )
            choices = tools.update_field(target.entity, action.field)
            if not choices:
                raise ValueError(
                    f"Missing required single-field update tool for {target.entity}.{action.field}"
                )
            operations.append(set(choices))
            dest = ValueSource(role=action.role, field=action.field)
            if dest == action.value_from or (
                action.condition and dest == action.condition.otherwise
            ):
                raise ValueError(
                    "Copying a field to itself cannot produce a state change"
                )
        elif isinstance(action, RecordCreated):
            allowed = domain.creatable_fields.get(action.entity, [])
            fields = {action.field, *action.fields_from}
            if (
                action.entity not in family.required_entities
                or action.field in action.fields_from
                or not fields <= set(allowed)
            ):
                raise ValueError(
                    "Each new record field must be authorized and supplied exactly once"
                )
            specs = domain.entities[action.entity].fields
            if specs[action.field].type != "string":
                raise ValueError(
                    "The primary new-record text must target a string field"
                )
            choices = tools.create_record(action.entity, fields)
            if not choices:
                raise ValueError(
                    "No approved creation tool accepts these fields and supplies all required fields"
                )
            operations.append(set(choices))
            for field, value in action.fields_from.items():
                source = source_field(value)
                destination = specs[field]
                if isinstance(destination, ReferenceField):
                    target = records.get(value.role)
                    if not (
                        (
                            value.field == "id"
                            and target
                            and target.entity == destination.target
                        )
                        or (
                            isinstance(source, ReferenceField)
                            and source.target == destination.target
                        )
                    ):
                        raise ValueError(
                            "A created reference must identify a record of the correct entity"
                        )
                elif (
                    source.type != destination.type
                    and not (destination.type == "number" and source.type == "integer")
                    and not (destination.type == "string" and source.type == "enum")
                ):
                    raise ValueError(f"Incompatible source type for new field {field}")
        elif isinstance(action, SlackPosted):
            require_service(action.service_id, {"slack"})
            destination = evidence.get(action.channel_role)
            if destination is None or destination.service_id != action.service_id:
                raise ValueError(
                    "Slack destination needs evidence in the selected service"
                )
            require_text(ValueSource(role=action.channel_role, field="content"))
            choices = tools.post_slack(action.service_id, threaded=action.in_thread)
            if not choices:
                raise ValueError("Missing approved Slack write tool")
            operations.append(set(choices))
        else:
            require_service(action.service_id, {"gmail"})
            used_services.add(action.service_id)
            if action.reply_to_role is not None:
                source = evidence.get(action.reply_to_role)
                if source is None or source.service_id != action.service_id:
                    raise ValueError(
                        "A reply must reference an email seeded in the same service"
                    )
                if action.recipient != ValueSource(role=source.role, field="sender"):
                    raise ValueError(
                        "The reply recipient must be the original email sender"
                    )
                choices = tools.reply_email(action.service_id)
                operation = "reply"
            else:
                choices = tools.send_email(action.service_id)
                operation = "send"
            if not choices:
                raise ValueError(
                    f"Missing required email {operation} tool for {action.service_id!r}"
                )
            operations.append(set(choices))
            require_text(action.recipient)
            if action.recipient.role in evidence and action.recipient.field != "sender":
                raise ValueError("An evidence recipient must use the email sender")
            if (
                action.recipient.role in records
                and source_field(action.recipient).type != "string"
            ):
                raise ValueError("An email recipient must use a string field")
    if plan.behavior_kind:
        _require_known(
            sorted(used_services), set(family.required_services), "family services"
        )
    else:
        _require_known(
            family.required_services, used_services, "required family services in plan"
        )
    if extra := evidence.keys() - used_evidence:
        raise ValueError(
            f"Evidence roles do not contribute to the outcome: {sorted(extra)}"
        )
    essential = {next(iter(group)) for group in operations if len(group) == 1}
    if extra := set(plan.required_tool_ids) - essential:
        raise ValueError(
            f"Tools are marked required but unnecessary for this outcome: {sorted(extra)}"
        )


def plan_structure(plan: TaskPlan) -> str:
    """Compare the reads, decisions and writes an agent must perform.

    Changing a field, test literal, wording, or unused contextual record alone
    does not add a workflow. Distinct roles in one store represent separate reads.
    """
    if plan.behavior_kind == "general":
        return json.dumps(
            {
                "behavior": plan.behavior_id,
                "tools": sorted(plan.required_tool_ids),
                "entities": sorted(
                    item.entity
                    for item in plan.initial_conditions
                    if isinstance(item, RecordPresent)
                ),
            },
            sort_keys=True,
        )
    requirements = {item.role: item for item in plan.initial_conditions}
    names: dict[str, str] = {}
    counts: Counter[str] = Counter()

    def role_name(role: str) -> str:
        if role not in names:
            item = requirements[role]
            store = item.entity if isinstance(item, RecordPresent) else item.service_id
            counts[store] += 1
            names[role] = f"{store}#{counts[store]}"
        return names[role]

    writes = []
    for action in plan.writes:
        if isinstance(action, FieldChanged):
            operation = {"write": "field_changed", "target": role_name(action.role)}
        elif isinstance(action, RecordCreated):
            operation = {
                "write": "create_record",
                "target": action.entity,
                "fields_read": sorted(
                    role_name(v.role) for v in action.fields_from.values()
                ),
            }
        elif isinstance(action, SlackPosted):
            operation = {
                "write": "slack_reply" if action.in_thread else "slack_post",
                "target": role_name(action.channel_role),
            }
        else:
            operation = {
                "write": "reply" if action.reply_to_role else "send",
                "target": action.service_id,
                "recipient_read": role_name(action.recipient.role),
            }
        operation["value_read"] = role_name(action.value_from.role)
        if calc := action.calculation:
            operation["calculation"] = calc.operation
            operation["operand_read"] = role_name(calc.operand.role)
        if action.condition:
            operation["branch_read"] = role_name(action.condition.source.role)
            operation["alternate_read"] = role_name(action.condition.otherwise.role)
        writes.append(operation)
    operation = writes[0] if len(writes) == 1 else {"writes": writes}
    return json.dumps(
        {"tools": sorted(plan.required_tool_ids), **operation}, sort_keys=True
    )


def summarize(plans: TaskPlans) -> tuple[dict[str, str], list[list[str]], dict]:
    signatures = {}
    exact = {}
    groups: dict[str, list[str]] = {}
    all_plans = [plan for family in plans.families for plan in family.plans]
    for family in plans.families:
        for plan in family.plans:
            identity = json.dumps(plan.model_dump(exclude={"id"}), sort_keys=True)
            if identity in exact:
                raise ValueError(f"Exact duplicate of plan {exact[identity]!r}")
            exact[identity] = plan.id
            signature = plan_structure(plan)
            signatures[plan.id] = f"{family.id} | {signature}"
            groups.setdefault(signature, []).append(plan.id)
    near_duplicates = [ids for ids in groups.values() if len(ids) > 1]
    coverage = {
        "families": {f.id: len(f.plans) for f in plans.families},
        "tools": dict(Counter(t for p in all_plans for t in p.required_tool_ids)),
        "capabilities": dict(
            Counter(c for p in all_plans for c in p.target_capabilities)
        ),
        "distinct_structures": len(groups),
        "conditional_plans": sum(
            any(
                isinstance(effect, WriteIntent) and effect.condition is not None
                for effect in plan.outcome_intents
            )
            for plan in all_plans
        ),
    }
    if any(p.behavior_id for p in all_plans):
        coverage["behaviors"] = dict(
            Counter(p.behavior_id for p in all_plans if p.behavior_id)
        )
    return signatures, near_duplicates, coverage


def validate_tasks(*, world_path: str | Path, plans_path: str | Path) -> TaskPlans:
    plans, _ = load_task_plans(load_world(world_path), plans_path)
    return plans


def load_task_plans(
    world: WorldDefinition, plans_path: str | Path
) -> tuple[TaskPlans, TaskPlanManifest]:
    """Check the plan artifacts against one already verified world revision."""
    require_runtime_validation(world)
    root = Path(plans_path).resolve()
    manifest = TaskPlanManifest.model_validate_json(
        (root / "manifest.json").read_bytes()
    )
    if (manifest.world_id, manifest.world_revision) != (
        world.manifest.world_id,
        world.manifest.world_revision,
    ):
        raise ValueError("Task plans reference a different world revision")
    if set(manifest.artifact_hashes) != {"tasks.json", "validation_report.json"}:
        raise ValueError(
            "Task plan manifest must hash tasks.json and validation_report.json"
        )
    assets = {}
    for name, digest in manifest.artifact_hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Task-plan artifact outside its bundle: {name}")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Task plan artifact hash mismatch for {name}")
        assets[name] = data
    if artifact_revision(manifest.artifact_hashes) != manifest.task_plans_revision:
        raise ValueError("Task plan revision mismatch")
    plans = TaskPlans.model_validate_json(assets["tasks.json"])
    report = TaskPlanReport.model_validate_json(assets["validation_report.json"])
    total = sum(len(f.plans) for f in plans.families)
    if (
        report.status != "passed"
        or (report.world_id, report.world_revision)
        != (manifest.world_id, manifest.world_revision)
        or report.accepted != total
        or report.rejected != len(report.rejections)
        or report.attempted != total + report.rejected
    ):
        raise ValueError("Task plan validation report disagrees with bundle contents")
    contracts = PlanningContracts.from_world(world)
    for family in plans.families:
        check_family(contracts, family)
        for plan in family.plans:
            check_plan(contracts, family, plan)
    if summarize(plans) != (report.signatures, report.near_duplicates, report.coverage):
        raise ValueError(
            "Task plan report signatures or coverage disagree with accepted plans"
        )
    return plans, manifest
