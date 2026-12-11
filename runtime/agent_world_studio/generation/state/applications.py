"""Build native Gmail and Slack seeds from canonical business and evidence roles."""

from base64 import urlsafe_b64decode
from datetime import UTC, datetime, timedelta
from email.errors import HeaderParseError
from email.headerregistry import Address
from typing import NamedTuple

from ...models import DomainModel, JsonObject, ServicesSpec
from ...runtime.session import WorldSession
from ...scenarios import InfeasibleScenario, ToolCall, WorldBackground
from ...task_plans import EvidencePresent
from ...verification.replay import call
from ..tasks.capabilities import ToolCapabilities
from ...runtime.seeds import scenario_time, stable_id


class _Channel(NamedTuple):
    id: str
    name: str
    created_at: str
    members: list[str]


class _Email(NamedTuple):
    id: str
    sender: str
    subject: str
    text: str
    date: str
    thread_id: str
    recipient: str = "dispatch@example.test"


class _Message(NamedTuple):
    id: str
    channel_id: str
    ts: str
    text: str
    created_at: str
    user_id: str
    thread_ts: str | None = None


def gmail_sender_bindings(
    domain: DomainModel,
    entities: dict[str, str],
    facts: dict[str, JsonObject],
    services: ServicesSpec,
    requirements: list[EvidencePresent],
) -> dict[str, str]:
    """Resolve a Gmail sender only from the declared email on its own subject."""
    gmail = {s.id for s in services.services if s.app == "gmail"}
    bindings = {}
    for item in requirements:
        if item.service_id not in gmail:
            continue
        subject = item.subject_role
        field = domain.entities[entities[subject]].fields.get("email")
        value = facts[subject].get("email")
        if field is None or field.type != "string" or value in (None, ""):
            continue
        if not isinstance(value, str):
            raise InfeasibleScenario(f"{subject}.email must contain one email address")
        try:
            address = Address(addr_spec=value)
        except (HeaderParseError, ValueError) as error:
            raise InfeasibleScenario(
                f"{subject}.email must contain one email address"
            ) from error
        if (
            not address.username
            or not address.domain
            or any(c.isspace() or c in ",;" for c in value)
        ):
            raise InfeasibleScenario(f"{subject}.email must contain one email address")
        bindings[item.role] = value
    return bindings


def build_evidence(
    provider: str,
    services: ServicesSpec,
    requirements: list[EvidencePresent],
    content: dict[str, str],
    ids: dict[str, str],
    seed: str,
    historical_days: int = 1,
    *,
    sender_bindings: dict[str, str] | None = None,
    unrelated_message_id: str | None = None,
    unrelated_slack_channel: str | None = None,
    background: WorldBackground | None = None,
    clock: datetime | None = None,
) -> tuple[JsonObject, dict[str, JsonObject]]:
    apps = {s.id: s.app for s in services.services}
    gmail = []
    channels = []
    messages = []
    roles = {}
    users = [
        {"id": "UDISPATCH", "name": "Dispatcher", "email": "dispatch@example.test"}
    ]
    anchor = clock or scenario_time(seed, historical_days)
    start = anchor - timedelta(minutes=max(30, len(requirements) + 1))
    timestamp = start.replace(tzinfo=None).isoformat()
    for index, req in enumerate(requirements, 1):
        app = apps[req.service_id]
        native_id = stable_id(seed, req.role)
        body = content[req.role]
        event_time = start + timedelta(minutes=index)
        if app == "gmail":
            sender = (sender_bindings or {}).get(
                req.role, f"contact-{native_id[:8]}@example.test"
            )
            ids[req.role] = native_id
            gmail.append(
                _Email(
                    native_id,
                    sender,
                    f"Case {ids[req.subject_role]}",
                    body,
                    event_time.replace(tzinfo=None).isoformat(),
                    stable_id(native_id, "thread"),
                )
            )
        elif app == "slack":
            channel_id = f"C{native_id[:10]}"
            ids[req.role] = channel_id
            channels.append(
                _Channel(
                    channel_id,
                    f"case-{ids[req.subject_role]}-{native_id[:4]}",
                    timestamp,
                    ["UDISPATCH"],
                )
            )
            messages.append(
                _Message(
                    native_id,
                    channel_id,
                    f"{int(event_time.timestamp())}.{index:06}",
                    body,
                    event_time.replace(tzinfo=None).isoformat(),
                    "UDISPATCH",
                )
            )
        else:
            raise InfeasibleScenario(f"No native evidence materializer for {app!r}")
        roles[req.role] = {"content": body}
        if app == "gmail":
            roles[req.role]["sender"] = sender

    if unrelated_message_id is not None:
        gmail.append(
            _Email(
                unrelated_message_id,
                f"contact-{unrelated_message_id[:8]}@example.test",
                "Contact details",
                "Please confirm the address for future correspondence.",
                timestamp,
                stable_id(unrelated_message_id, "thread"),
            )
        )
    if unrelated_slack_channel is not None:
        channels.append(
            _Channel(
                unrelated_slack_channel, "other-dispatch", timestamp, ["UDISPATCH"]
            )
        )
        messages.append(
            _Message(
                stable_id(seed, "unrelated_slack"),
                unrelated_slack_channel,
                f"{int(start.timestamp())}.000001",
                "Shift handover",
                timestamp,
                "UDISPATCH",
            )
        )
    result = {}
    if background is not None:
        if "slack" in apps.values():
            users.extend(
                {"id": p.id, "name": p.name, "email": p.email}
                for p in background.employees
            )
        emails = {
            p.id: p.email
            for group in (background.customers, background.employees)
            for p in group
        }
        history = "C" + stable_id(background.world_revision, "population/history")
        first_slack = next(
            (e for e in background.events if e.app == "slack" and not e.thread_id), None
        )
        if first_slack is not None:
            channels.append(
                _Channel(
                    history,
                    "operations-history",
                    first_slack.at.replace(tzinfo=None).isoformat(),
                    [u["id"] for u in users],
                )
            )
        slack_roots = {}
        slack_channels = {}
        channel_ids = {
            f"conversation-{e.thread_id[:8]}": "C" + e.thread_id
            for e in background.events
            if e.app == "slack" and e.thread_id and not e.channel
        }
        mailbox_users = {u["email"]: u["id"] for u in users}
        for event in sorted(background.events, key=lambda e: e.at):
            at = event.at.astimezone(UTC).replace(tzinfo=None).isoformat()
            if event.app == "gmail":
                sender = event.sender or emails.get(
                    event.customer_id or event.employee_id, "operations@example.test"
                )
                gmail.append(
                    _Email(
                        event.id,
                        sender,
                        event.subject,
                        event.text,
                        at,
                        event.thread_id or stable_id(event.id, "thread"),
                        event.recipient or "dispatch@example.test",
                    )
                )
            elif event.app == "slack":
                channel = history
                ts = f"{event.at.timestamp():.6f}"
                author = event.employee_id or "UDISPATCH"
                parent = None
                if event.thread_id:
                    author = mailbox_users[event.sender]
                    members = sorted({author, mailbox_users[event.recipient]})
                    name = event.channel or f"conversation-{event.thread_id[:8]}"
                    channel = channel_ids.get(name) or "C" + stable_id(
                        background.world_revision, f"slack/channel/{name}"
                    )
                    if channel not in slack_channels:
                        slack_channels[channel] = _Channel(channel, name, at, members)
                    else:
                        roster = slack_channels[channel].members
                        roster.extend(
                            member for member in members if member not in roster
                        )
                    parent = slack_roots.get(event.thread_id)
                    if parent is None:
                        slack_roots[event.thread_id] = ts
                messages.append(
                    _Message(
                        event.id,
                        channel,
                        ts,
                        event.text,
                        at,
                        author,
                        parent,
                    )
                )
        channels.extend(slack_channels.values())
        if (
            provider == "automationbench"
            and "hubspot" in apps.values()
            and background.customers
        ):
            result["hubspot"] = {
                "contacts": [
                    {
                        "id": p.id,
                        "email": p.email,
                        "firstname": p.first_name,
                        "lastname": p.last_name,
                        "lifecycle_stage": "customer",
                        "created_at": background.as_of.isoformat(),
                        "updated_at": background.as_of.isoformat(),
                    }
                    for p in background.customers
                ]
            }
    if provider == "automationbench":
        result["meta"] = {"current_time": anchor.isoformat()}
        if gmail:
            result["gmail"] = {
                "messages": [
                    {
                        "id": m.id,
                        "thread_id": m.thread_id,
                        "from_": m.sender,
                        "to": [m.recipient],
                        "subject": m.subject,
                        "body_plain": m.text,
                        "date": m.date + "Z",
                        "internal_date": m.date + "Z",
                    }
                    for m in gmail
                ]
            }
        if channels or len(users) > 1:
            result["slack"] = {
                "users": users,
                "channels": [
                    {"id": c.id, "name": c.name, "member_ids": c.members}
                    for c in channels
                ],
                "messages": [
                    {
                        "id": m.id,
                        "ts": m.ts,
                        "channel_id": m.channel_id,
                        "user_id": m.user_id,
                        "text": m.text,
                        "created_at": m.created_at + "Z",
                        **({"thread_ts": m.thread_ts} if m.thread_ts else {}),
                    }
                    for m in messages
                ],
            }
    elif provider == "env0":
        if gmail:
            result["gmail"] = {
                "users": {
                    "default": {
                        "user": {
                            "id": "default",
                            "email": "dispatch@example.test",
                            "displayName": "Dispatcher",
                        },
                        "threads": [
                            {"id": key}
                            for key in dict.fromkeys(m.thread_id for m in gmail)
                        ],
                        "messages": [
                            {
                                "id": m.id,
                                "threadId": m.thread_id,
                                "sender": m.sender,
                                "to": m.recipient,
                                "subject": m.subject,
                                "body": m.text,
                                "internalDate": m.date,
                            }
                            for m in gmail
                        ],
                    }
                }
            }
        if channels or len(users) > 1:
            result["slack"] = {
                "workspaces": {
                    "workspace_001": {
                        "workspace": {
                            "id": "workspace_001",
                            "team_id": "TDISPATCH",
                            "name": "Dispatch",
                        },
                        "users": users,
                        "channels": [
                            {
                                "id": c.id,
                                "name": c.name,
                                "creator_id": "UDISPATCH",
                                "created_at": c.created_at,
                            }
                            for c in channels
                        ],
                        "channel_members": [
                            {"channel_id": c.id, "user_id": member}
                            for c in channels
                            for member in c.members
                        ],
                        "messages": [
                            {k: v for k, v in m._asdict().items() if v is not None}
                            for m in messages
                        ],
                    }
                }
            }
    else:
        raise InfeasibleScenario(
            f"No scenario materializer registered for {provider!r}"
        )
    return result, roles


def observed_evidence(provider: str, app: str, result: JsonObject) -> JsonObject:
    if app == "slack":
        messages = result["messages"]
        if len(messages) != 1:
            raise InfeasibleScenario(
                "Expected one operational message in the task channel"
            )
        return {"content": messages[0]["text"]}
    if provider == "automationbench":
        message = result["message"]
        return {"content": message["body_plain"], "sender": message["from"]}
    payload = result["payload"]
    header = next(h["value"] for h in payload["headers"] if h["name"].lower() == "from")
    data = payload["body"]["data"]
    body = urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode()
    return {"content": body, "sender": header}


def validate_evidence(
    session: WorldSession,
    provider: str,
    apps: dict[str, str],
    requirements: list[EvidencePresent],
    facts: dict[str, JsonObject],
    ids: dict[str, str],
    required_tool_ids: list[str],
) -> None:
    """Read every seeded clue, including the inactive side of conditional workflows."""
    catalog = ToolCapabilities(
        [tool for tool in session.tools() if tool.id in required_tool_ids]
    )
    for requirement in requirements:
        app = apps[requirement.service_id]
        reads = catalog.read_evidence(requirement.service_id)
        if not reads:
            raise InfeasibleScenario(f"No scoped read for {requirement.role}")
        name = "message_id" if app == "gmail" else "channel"
        result = call(
            session, ToolCall(tool_id=reads[0], arguments={name: ids[requirement.role]})
        )
        if observed_evidence(provider, app, result) != facts[requirement.role]:
            raise InfeasibleScenario(
                f"Observable {app} evidence differs from the seed for {requirement.role}"
            )
