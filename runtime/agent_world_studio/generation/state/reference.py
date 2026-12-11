"""Construct reference calls by reading only the agent's public locators and tools."""

from datetime import UTC, datetime, timedelta

from pydantic import JsonValue

from ...models import JsonObject
from ...runtime.session import WorldSession
from ...runtime.world import WorldDefinition
from ...scenarios import (
    InfeasibleScenario,
    ReferenceSolution,
    SearchAlternatives,
    ToolCall,
)
from ...task_plans import (
    WriteIntent,
    FieldChanged,
    RecordPresent,
    RecordCreated,
    ResponseSent,
    SlackPosted,
    TaskPlan,
    ValueSource,
)
from ...verification.replay import call
from ...verification.email import email_body_matches
from ..tasks.capabilities import ToolCapabilities
from ..verifiers import value_for
from .applications import observed_evidence
from .search import Candidate, SearchClues, SearchResult


def build_solution(
    *,
    world: WorldDefinition,
    plan: TaskPlan,
    effect: WriteIntent,
    ids: dict[str, str],
    session: WorldSession,
    wrong_value: str,
    distractor_id: str,
    additional: tuple[WriteIntent, ...] = (),
    distractor_thread_ts: str | None = None,
    search: SearchClues | None = None,
    selected: SearchResult | None = None,
) -> ReferenceSolution:
    catalog = ToolCapabilities(
        [t for t in session.tools() if t.id in plan.required_tool_ids]
    )
    apps = {service.id: service.app for service in world.services.services}
    provider = next(iter(world.manifest.provider_versions))
    requirements = {req.role: req for req in plan.initial_conditions}
    actions: list[ToolCall] = []
    observations = {}

    def execute(candidates: list[str], args: JsonObject) -> JsonObject:
        if not candidates:
            raise InfeasibleScenario(
                "The task's required tools lack a compatible operation"
            )
        action = ToolCall(tool_id=candidates[0], arguments=args)
        if action not in actions:
            observations[len(actions)] = call(session, action)
            actions.append(action)
        return observations[actions.index(action)]

    def read(source: ValueSource) -> JsonValue:
        req = requirements[source.role]
        if isinstance(req, RecordPresent):
            data = execute(
                catalog.read_field(req.entity, source.field), {"id": ids[source.role]}
            )
        else:
            app = apps[req.service_id]
            arg = "message_id" if app == "gmail" else "channel"
            observed = execute(
                catalog.read_evidence(req.service_id), {arg: ids[source.role]}
            )
            data = observed_evidence(provider, app, observed)
        if source.field not in data:
            raise InfeasibleScenario(
                f"Tool result does not expose {source.role}.{source.field}"
            )
        return data[source.field]

    def writes(effect: WriteIntent, *, negative: bool):
        value = value_for(effect, read)
        if negative and email_body_matches(
            wrong_value,
            value,
            effect.body_match if isinstance(effect, ResponseSent) else "exact",
        ):
            raise InfeasibleScenario(
                "Negative test value equals the observed correct value"
            )
        if isinstance(effect, FieldChanged):
            target = requirements[effect.role]
            tools = catalog.update_field(target.entity, effect.field)
            args = {"id": ids[effect.role], "changes": {effect.field: value}}
            wrong = {**args, "changes": {effect.field: wrong_value}}
            side = {**args, "id": distractor_id}
        elif isinstance(effect, RecordCreated):
            values = {
                effect.field: value,
                **{key: read(source) for key, source in effect.fields_from.items()},
            }
            tools = catalog.create_record(effect.entity, set(values))
            args = {"values": values}
            wrong = {"values": {**values, effect.field: wrong_value}}
            side = wrong
        elif isinstance(effect, SlackPosted):
            channel = ids[effect.channel_role]
            original = execute(
                catalog.read_evidence(effect.service_id), {"channel": channel}
            )
            tools = catalog.post_slack(effect.service_id, threaded=effect.in_thread)
            args = {"channel": channel, "text": value}
            if effect.in_thread:
                args["thread_ts"] = original["messages"][0]["ts"]
            wrong = {**args, "text": wrong_value}
            side = {**args, "channel": f"C{distractor_id[:10]}"}
            if effect.in_thread and negative:
                side["thread_ts"] = distractor_thread_ts
        else:
            recipient = read(effect.recipient)
            if effect.reply_to_role is not None:
                original = execute(
                    catalog.read_evidence(effect.service_id),
                    {"message_id": ids[effect.reply_to_role]},
                )
                tools = catalog.reply_email(effect.service_id)
                args = {"message_id": original["message"]["id"], "body": value}
                side = {**args, "message_id": distractor_id}
            else:
                tools = catalog.send_email(effect.service_id)
                args = {"to": recipient, "subject": "Requested update", "body": value}
                side = {**args, "to": "unrelated@example.test"}
                if recipient.casefold() == "unrelated@example.test":
                    side["to"] = "other@example.test"
            wrong = {**args, "body": wrong_value}
        if not tools:
            raise InfeasibleScenario("The task lacks a compatible approved write tool")

        return (
            ToolCall(tool_id=tools[0], arguments=args),
            ToolCall(tool_id=tools[0], arguments=wrong),
            ToolCall(tool_id=tools[0], arguments=side),
        )

    if search is not None:
        search_tools = catalog.search_email(effect.service_id)
        query = {"query": f"from:{search.sender}", "max_results": 100}
        result = execute(search_tools, query)
        if result["has_more"]:
            result = execute(
                search_tools, {**query, "max_results": result["total_matched"]}
            )
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        observed = search.resolve(
            [
                Candidate(
                    m["id"],
                    m["thread_id"],
                    m["from"],
                    m["subject"],
                    epoch + timedelta(milliseconds=m["date"]),
                )
                for m in result["messages"]
            ]
        )
        if observed != selected:
            raise InfeasibleScenario(
                "Public Gmail search results disagree with the authored threads or timestamps"
            )
        ids = {effect.reply_to_role: observed.latest.id}
        distractor_id = observed.other_topic.id
    correct, wrong, side = writes(effect, negative=True)
    subsequent = [writes(step, negative=False)[0] for step in additional]
    return ReferenceSolution(
        actions=[*actions, correct, *subsequent],
        wrong_actions=[*actions, wrong, *subsequent],
        side_effect_actions=[*actions, correct, *subsequent, side],
        search_alternatives=SearchAlternatives(
            older_thread=ToolCall(
                tool_id=correct.tool_id,
                arguments={**correct.arguments, "message_id": observed.older.id},
            ),
            other_topic=side,
        )
        if search is not None
        else None,
    )
