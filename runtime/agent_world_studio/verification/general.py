"""Grade authored outcomes against actual before/after state, tool receipts and answer."""

from copy import deepcopy
from datetime import datetime

from ..artifacts import digest_json
from ..general_tasks import GeneralVerifier
from ..models import JsonObject
from ..runtime.session import WorldState
from ..scenarios import AssertionResult, InfeasibleScenario, VerificationResult
from .judge import RubricInput, RubricJudge
from .queries import attempt_database, run_query
from .slack import slack_messages


def _allow_domain(
    spec: GeneralVerifier, initial: WorldState, remaining: WorldState
) -> None:
    old = {
        entity: {row["id"]: row for row in rows}
        for entity, rows in initial["domain"].items()
    }
    current = {
        entity: {row["id"]: row for row in rows}
        for entity, rows in remaining["domain"].items()
    }
    for scope in spec.updates:
        before = old.get(scope.entity, {}).get(scope.record_id)
        if before is None or not set(scope.fields) <= before.keys():
            raise InfeasibleScenario(
                f"Invalid update scope on {scope.entity} {scope.record_id}"
            )
        after = current.get(scope.entity, {}).get(scope.record_id)
        if after is not None:
            for field in scope.fields:
                after[field] = before[field]
    for insert in spec.inserts:
        if insert.entity not in old:
            raise InfeasibleScenario(f"Unknown insert entity {insert.entity}")
        rows = remaining["domain"][insert.entity]
        additions = [row for row in rows if row["id"] not in old[insert.entity]]
        if len(additions) <= insert.max_count:
            remaining["domain"][insert.entity] = [
                row for row in rows if row["id"] in old[insert.entity]
            ]


def _allow_email(
    spec: GeneralVerifier, initial: WorldState, remaining: WorldState, provider: str
) -> None:
    if not spec.emails:
        return
    if "gmail" not in initial["provider"]:
        raise InfeasibleScenario("Email scope requires a Gmail service")
    old = initial["provider"]["gmail"]
    after = remaining["provider"]["gmail"]
    if provider == "env0":
        old, after = old["users"]["default"], after["users"]["default"]
    original_ids = {m["id"] for m in old["messages"]}
    removed_threads = set()
    for scope in spec.emails:
        allowed = []
        for m in after["messages"]:
            if m["id"] in original_ids or m.get("cc") or m.get("bcc"):
                continue
            if provider == "automationbench":
                sent = "SENT" in m["label_ids"]
                recipients = m["to"]
            else:
                sent = m["isSent"]
                recipients = [m["to"]]
            if sent and [r.casefold() for r in recipients] == [
                scope.recipient.casefold()
            ]:
                allowed.append(m)
        if len(allowed) <= scope.max_count:
            for m in allowed:
                after["messages"].remove(m)
                if provider == "env0":
                    removed_threads.add(m["threadId"])
    if removed_threads:
        old_threads = {t["id"] for t in old["threads"]}
        after["threads"] = [
            t
            for t in after["threads"]
            if t["id"] in old_threads or t["id"] not in removed_threads
        ]
        after["user"]["historyId"] = old["user"]["historyId"]


def _allow_slack(
    spec: GeneralVerifier, initial: WorldState, remaining: WorldState, provider: str
) -> None:
    if not spec.slack_posts:
        return
    if "slack" not in initial["provider"]:
        raise InfeasibleScenario("Slack scope requires a Slack service")
    before = slack_messages(initial["provider"]["slack"], provider)
    after = slack_messages(remaining["provider"]["slack"], provider)
    existing = {(m["channel_id"], m["ts"]) for m in before}
    for post in spec.slack_posts:
        added = [
            m
            for m in after
            if m["channel_id"] == post.channel_id
            and (post.channel_id, m["ts"]) not in existing
        ]
        if len(added) <= post.max_count:
            for m in added:
                after.remove(m)
                parent_ts = m.get("thread_ts")
                if (post.channel_id, parent_ts) in existing:
                    parent = next(
                        (
                            p
                            for p in after
                            if p["ts"] == parent_ts
                            and p["channel_id"] == post.channel_id
                        ),
                        None,
                    )
                    if parent is not None:
                        parent["reply_count"] -= 1


def _allow_slack_dms(
    spec: GeneralVerifier, initial: WorldState, remaining: WorldState, provider: str
) -> None:
    if not spec.slack_dms:
        return
    if provider != "automationbench" or "slack" not in initial["provider"]:
        raise InfeasibleScenario("Slack DM scope requires AutomationBench Slack")
    from automationbench.schema.slack.channel import Channel
    from automationbench.schema.slack.message import Message

    before = initial["provider"]["slack"]
    after = remaining["provider"]["slack"]
    users = {u["id"]: u for u in before["users"]}
    old_channels = {c["id"] for c in before["channels"]}
    old_messages = {(m["channel_id"], m["ts"]) for m in before["messages"]}
    for scope in spec.slack_dms:
        recipient = users.get(scope.recipient_id)
        if recipient is None:
            raise InfeasibleScenario(f"Unknown Slack DM recipient {scope.recipient_id}")
        members = [scope.recipient_id, "UAUTHUSER"]
        # The native send tool reuses the first DM containing this recipient.
        channel = next(
            (
                c
                for c in before["channels"]
                if c["channel_type"] == "dm" and scope.recipient_id in c["member_ids"]
            ),
            None,
        )
        is_new = channel is None
        if is_new:
            candidates = [
                c
                for c in after["channels"]
                if c["id"] not in old_channels
                and c
                == Channel(
                    id=c["id"],
                    name=f"dm-{recipient['username']}",
                    is_private=True,
                    channel_type="dm",
                    member_ids=members,
                ).model_dump(mode="json")
            ]
            if len(candidates) != 1:
                continue
            channel = candidates[0]
        elif not channel["is_private"] or sorted(channel["member_ids"]) != sorted(
            members
        ):
            continue
        added = [
            m
            for m in after["messages"]
            if m["channel_id"] == channel["id"]
            and (m["channel_id"], m["ts"]) not in old_messages
        ]
        if not 0 < len(added) <= scope.max_count:
            continue
        # Permit only the message fields produced by a direct send. A later edit,
        # deletion, reaction or thread reply remains observable to the guard.
        for m in added:
            expected = Message(
                ts=m["ts"],
                channel_id=channel["id"],
                user_id="USLACKBOT" if m["is_bot"] else "UAUTHUSER",
                text=m["text"],
                is_bot=m["is_bot"],
                bot_name=m["bot_name"] if m["is_bot"] else None,
                created_at=m["created_at"],
            ).model_dump(mode="json")
            if m["created_at"] and m == expected:
                after["messages"].remove(m)
                if is_new and channel in after["channels"]:
                    after["channels"].remove(channel)


def check_general(
    spec: GeneralVerifier,
    *,
    provider: str,
    initial: WorldState,
    final: WorldState,
    trace: list[JsonObject],
    answer: str,
    instruction: str,
    clock: datetime | None,
    judge: RubricJudge | None,
) -> VerificationResult:
    assertions = []
    with attempt_database(initial, final, trace) as db:
        for check in spec.checks:
            rows = run_query(db, check.sql, clock=clock, answer=answer)
            if len(rows) != 1 or len(rows[0]) != 1:
                raise InfeasibleScenario(
                    f"{check.id} must return one row with a boolean column"
                )
            value = next(iter(rows[0].values()))
            if value is not None and (type(value) is not int or value not in (0, 1)):
                raise InfeasibleScenario(f"{check.id} must return a SQLite boolean")
            assertions.append(
                AssertionResult(
                    id=check.id,
                    passed=value == 1,
                    expected=True,
                    observed=value,
                    evidence="Read-only query over the attempt.",
                )
            )
        if rubric := spec.rubric:
            facts = run_query(
                db, rubric.evidence_sql, clock=clock, answer="", evidence=True
            )
            item = RubricInput(
                instruction=instruction,
                criterion=rubric.criterion,
                evidence=facts,
                answer=answer,
            )
            if not answer.strip():
                passed, reason = False, "The attempt supplied no final answer."
            elif judge is None:
                raise ValueError(
                    "Grading a written answer against a rubric requires evaluator judge settings"
                )
            else:
                decision = judge(item)
                passed, reason = decision.passed, decision.reason
            assertions.append(
                AssertionResult(
                    id="answer_rubric",
                    passed=passed,
                    expected=rubric.criterion,
                    observed=digest_json(item.model_dump(mode="json")),
                    evidence=reason,
                )
            )
    remaining = deepcopy(final)
    _allow_domain(spec, initial, remaining)
    _allow_email(spec, initial, remaining, provider)
    _allow_slack_dms(spec, initial, remaining, provider)
    _allow_slack(spec, initial, remaining, provider)
    expected, observed = digest_json(initial), digest_json(remaining)
    assertions.append(
        AssertionResult(
            id="unrelated_state",
            passed=observed == expected,
            expected=expected,
            observed=observed,
            evidence="Compared both stores outside the declared mutation scopes.",
        )
    )
    return VerificationResult(
        score=int(all(a.passed for a in assertions)), assertions=assertions
    )
