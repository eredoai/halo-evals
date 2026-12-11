from ..models import JsonObject
from ..scenarios import AssertionResult, SlackMessageAdded


def slack_messages(slack: JsonObject, provider: str) -> list[JsonObject]:
    if provider == "automationbench":
        return slack["messages"]
    if provider == "env0":
        return slack["workspaces"]["workspace_001"]["messages"]
    raise ValueError(f"No Slack state inspector for {provider!r}")


def check_slack(
    check: SlackMessageAdded, before: list[JsonObject], remaining: list[JsonObject]
) -> AssertionResult:
    original_ts = {m["ts"] for m in before if m["channel_id"] == check.channel_id}
    if check.parent_ts is not None and check.parent_ts not in original_ts:
        raise ValueError("Slack reply target is absent from the initial channel")
    matches = []
    for message in remaining:
        if (
            message["channel_id"] != check.channel_id
            or message["ts"] in original_ts
            or message["text"] != check.text
        ):
            continue
        parent = message.get("thread_ts")
        if parent == message["ts"]:
            parent = None
        if parent == check.parent_ts:
            matches.append(message)
    if len(matches) == 1:
        remaining.remove(matches[0])
        if check.parent_ts is not None:
            parent = next(
                (
                    m
                    for m in remaining
                    if m["channel_id"] == check.channel_id
                    and m["ts"] == check.parent_ts
                ),
                None,
            )
            if parent is not None:
                # Both simulators increment the parent once for a successful thread reply.
                parent["reply_count"] -= 1
    return AssertionResult(
        id=check.id,
        passed=len(matches) == 1,
        expected={
            "channel": check.channel_id,
            "parent": check.parent_ts,
            "text": check.text,
        },
        observed={"matching_timestamps": [m["ts"] for m in matches]},
        evidence=f"{len(matches)} new Slack messages matched the requested destination and text.",
    )
