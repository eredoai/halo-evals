"""Render the public task from the plan and agent-visible record identifiers."""

import re

from ...models import PolicySpec
from ...scenarios import TaskSpec
from ...task_plans import (
    EvidencePresent,
    TaskPlan,
)
from .search import SearchClues


def render_task(
    *,
    plan: TaskPlan,
    family_id: str,
    scenario_id: str,
    public_ids: dict[str, str],
    app_names: dict[str, str],
    policies: list[PolicySpec],
    search: SearchClues | None = None,
) -> TaskSpec:
    bindings = {role + "_id": value for role, value in public_ids.items()}
    instruction = re.sub(
        r"{{\s*([a-z][a-z_0-9]*)\s*}}",
        lambda m: bindings[m[1]],
        plan.instruction_template,
    )
    locators = []
    if search is not None:
        instruction += (
            f"\nFind the latest email from {search.sender} whose subject contains "
            f'"{search.subject_contains}". Reply in that thread with this exact text:\n'
            f"{plan.writes[0].reply_text}"
        )
    for req in plan.initial_conditions:
        if search is not None or req.role + "_id" in plan.bindings_required:
            continue
        if isinstance(req, EvidencePresent):
            kind = (
                "Gmail message"
                if app_names[req.service_id] == "gmail"
                else "Slack channel"
            )
        else:
            kind = f"{req.entity.replace('_', ' ')} record"
        locators.append(
            f"- {req.role.replace('_', ' ')} ({kind}) — {public_ids[req.role]}"
        )

    if locators:
        instruction += "\n\nAdditional record and message IDs\n" + "\n".join(locators)
    if policies:
        instruction += "\n\nCompany policy\n" + "\n".join(
            policy.text for policy in policies
        )
    return TaskSpec(
        scenario_id=scenario_id,
        task_plan_id=plan.id,
        family_id=family_id,
        instruction=instruction,
        required_tool_ids=plan.required_tool_ids,
        allowed_tool_ids=plan.allowed_tool_ids,
        difficulty=plan.difficulty_target,
    )
