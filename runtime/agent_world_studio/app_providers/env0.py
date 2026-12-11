"""Run env0 Gmail and Slack in isolated processes with private Unix sockets."""

import json
import subprocess
import sys
from base64 import urlsafe_b64encode
from contextlib import ExitStack
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic, sleep
from typing import Annotated, Literal

import httpx
from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError

from ..models import (
    ContractModel,
    JsonObject,
    NonBlankText,
    ResolvedProviderConfig,
    ServiceSpec,
)
from .contracts import (
    AppSpec,
    AppToolSpec,
    ProviderCapabilities,
    ProviderInfrastructureError,
    ProviderSession,
    ProviderSessionClosed,
    ToolError,
    ToolFailure,
    ToolResult,
    ToolSuccess,
)
from .env0_seed import NativeId, SNAPSHOTS, seed_model
from .revisions import ENV0_REVISION

_APPS = {
    "gmail": ("Gmail", "email", "Read, search, and send email in a simulated mailbox."),
    "slack": (
        "Slack",
        "team_messaging",
        "List channels, read history, and post messages.",
    ),
}
_CAPABILITIES = ProviderCapabilities(
    custom_seeding=True,
    tool_execution=True,
    state_inspection=True,
    reset=True,
    session_isolation=True,
)
_MAILBOX = "/gmail/v1/users/{user_id}/messages"
_RESPONSE_OBJECT = TypeAdapter(
    JsonObject, config=ConfigDict(allow_inf_nan=False, hide_input_in_errors=True)
)


class _Arguments(ContractModel):
    model_config = ConfigDict(strict=True)


class _GmailArguments(_Arguments):
    user_id: NativeId = "me"


class _ListEmail(_GmailArguments):
    query: str = Field(default="", serialization_alias="q")
    max_results: Annotated[int, Field(ge=1, le=500)] = Field(
        default=100, serialization_alias="maxResults"
    )
    page_token: str | None = Field(default=None, serialization_alias="pageToken")


class _GetEmail(_GmailArguments):
    message_id: NativeId


class _SendEmail(_GmailArguments):
    to: Annotated[str, StringConstraints(pattern=r"^[^\r\n]+$")]
    subject: Annotated[str, StringConstraints(pattern=r"^[^\r\n]*$")]
    body: str


class _SlackArguments(_Arguments):
    workspace_id: NativeId = "workspace_001"


class _SlackList(_SlackArguments):
    cursor: str | None = None
    limit: Annotated[int, Field(ge=1, le=200)] = 100


class _SlackHistory(_SlackList):
    channel: NativeId


class _SlackPost(_SlackArguments):
    channel: NativeId
    text: NonBlankText


class _SlackReply(_SlackPost):
    thread_ts: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+$")]


@dataclass(frozen=True)
class _Action:
    app: str
    description: str
    method: Literal["GET", "POST"]
    path: str
    arguments: type[_Arguments]


_ACTIONS = {
    "gmail_list_emails": _Action(
        "gmail", "Search a mailbox for messages.", "GET", _MAILBOX, _ListEmail
    ),
    "gmail_get_email_by_id": _Action(
        "gmail",
        "Read a message by ID.",
        "GET",
        _MAILBOX + "/{message_id}",
        _GetEmail,
    ),
    "gmail_send_email": _Action(
        "gmail", "Send a plain-text email.", "POST", _MAILBOX + "/send", _SendEmail
    ),
    "slack_list_channels": _Action(
        "slack", "List Slack channels.", "GET", "/api/conversations.list", _SlackList
    ),
    "slack_list_channel_messages": _Action(
        "slack",
        "Read messages in a Slack channel.",
        "GET",
        "/api/conversations.history",
        _SlackHistory,
    ),
    "slack_send_channel_message": _Action(
        "slack",
        "Post a message in a Slack channel.",
        "POST",
        "/api/chat.postMessage",
        _SlackPost,
    ),
    "slack_reply_to_channel_message": _Action(
        "slack",
        "Reply in an existing Slack thread.",
        "POST",
        "/api/chat.postMessage",
        _SlackReply,
    ),
}


def _tools(app_ids: set[str]) -> list[AppToolSpec]:
    return [
        AppToolSpec(
            app_id=action.app,
            name=name,
            description=action.description,
            parameters=action.arguments.model_json_schema(),
        )
        for name, action in _ACTIONS.items()
        if action.app in app_ids
    ]


class Env0Provider:
    id = "env0"
    version = ENV0_REVISION

    def list_apps(self) -> list[AppSpec]:
        return [
            AppSpec(
                app_id=app_id,
                provider=self.id,
                name=name,
                description=description,
                categories=[category],
                capabilities=_CAPABILITIES.model_copy(),
                seed_schema=type(SNAPSHOTS[app_id]).model_json_schema(),
                tools=_tools({app_id}),
            )
            for app_id, (name, category, description) in _APPS.items()
        ]

    def seed_schema(self, app_ids: list[str]) -> JsonObject:
        return seed_model(app_ids).model_json_schema()

    def create(
        self,
        config: ResolvedProviderConfig,
        services: list[ServiceSpec],
        seed: JsonObject,
    ) -> ProviderSession:
        if config.provider != self.id or config.version != self.version:
            raise ValueError(f"Expected config for env0 revision {self.version}")
        if any(service.provider != self.id for service in services):
            raise ValueError("All env0 services must use the env0 provider")
        app_ids = [service.app for service in services]
        baseline = seed_model(app_ids).model_validate(seed).model_dump(mode="json")
        with ExitStack() as ownership:
            root = Path(ownership.enter_context(TemporaryDirectory(prefix="env0-")))
            clients = {
                app_id: _start_app(ownership, root / app_id, app_id, snapshot)
                for app_id, snapshot in baseline.items()
            }
            return _Env0Session(clients, ownership.pop_all())


def _stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _start_app(
    ownership: ExitStack, root: Path, app_id: str, snapshot: JsonObject
) -> httpx.Client:
    root.mkdir()
    (root / "initial.json").write_text(json.dumps(snapshot), encoding="utf-8")
    log = root / "server.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agent_world_studio.app_providers.env0_server",
                app_id,
                str(root),
            ],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={"AUTH_ENABLED": "0", "TZ": "UTC"},
        )
    ownership.callback(_stop, process)
    client = ownership.enter_context(
        httpx.Client(
            base_url="http://env0",
            transport=httpx.HTTPTransport(uds=str(root / "http.sock")),
            timeout=10,
            trust_env=False,
        )
    )
    deadline = monotonic() + 15
    while process.poll() is None and monotonic() < deadline:
        try:
            client.get("/health", timeout=0.5).raise_for_status()
        except httpx.TransportError:
            sleep(0.05)
        except httpx.HTTPStatusError as error:
            raise ProviderInfrastructureError(
                f"env0 {app_id} health check returned HTTP {error.response.status_code}"
            ) from error
        else:
            _reset(client)
            return client
    detail = log.read_text(encoding="utf-8", errors="replace")[-2000:]
    raise ProviderInfrastructureError(f"env0 {app_id} failed to start: {detail}")


def _response_object(response: httpx.Response, operation: str) -> JsonObject:
    try:
        return _RESPONSE_OBJECT.validate_json(response.content)
    except ValidationError as error:
        raise ProviderInfrastructureError(
            f"env0 {operation} expected a JSON object in the response"
        ) from error


def _admin_request(client: httpx.Client, method: str, path: str) -> JsonObject:
    try:
        response = client.request(method, path).raise_for_status()
    except httpx.HTTPError as error:
        raise ProviderInfrastructureError(f"env0 {path} failed") from error
    return _response_object(response, path)


def _reset(client: httpx.Client) -> None:
    result = _admin_request(client, "POST", "/_admin/reset")
    if result.get("status") != "ok":
        raise ProviderInfrastructureError("env0 reset failed")


def _request(client: httpx.Client, action: _Action, args: _Arguments) -> httpx.Response:
    data = args.model_dump(by_alias=True, exclude_none=True)
    headers = {}
    path = action.path
    if isinstance(args, _GmailArguments):
        path = path.replace("{user_id}", data.pop("user_id"))
    if isinstance(args, _GetEmail):
        path = path.replace("{message_id}", data.pop("message_id"))
    if isinstance(args, _SendEmail):
        message = EmailMessage()
        message["To"] = args.to
        message["Subject"] = args.subject
        # Encode the exact UTF-8 bytes. The text MIME builder appends a line ending.
        message.set_content(
            args.body.encode(),
            maintype="text",
            subtype="plain",
            params={"charset": "utf-8"},
        )
        data = {"raw": urlsafe_b64encode(message.as_bytes()).decode("ascii")}
    if isinstance(args, _SlackArguments):
        headers["X-Mock-Slack-Workspace"] = data.pop("workspace_id")
    if action.method == "GET":
        return client.get(path, params=data, headers=headers)
    headers["Content-Type"] = "application/json; charset=utf-8"
    return client.post(path, json=data, headers=headers)


class _Env0Session:
    def __init__(self, clients: dict[str, httpx.Client], resources: ExitStack) -> None:
        self._clients = clients
        self._resources: ExitStack | None = resources
        self._lock = RLock()

    def _require_open(self) -> None:
        if self._resources is None:
            raise ProviderSessionClosed("env0 session is closed")

    def tools(self) -> list[AppToolSpec]:
        with self._lock:
            self._require_open()
            return _tools(set(self._clients))

    def execute(self, tool: str, args: JsonObject) -> ToolResult:
        with self._lock:
            self._require_open()
            action = _ACTIONS.get(tool)
            if action is None or action.app not in self._clients:
                return ToolFailure(
                    error=ToolError(
                        code="unknown_tool", message=f"Unknown tool {tool!r}"
                    )
                )
            try:
                arguments = action.arguments.model_validate(args)
            except ValidationError as error:
                return ToolFailure(
                    error=ToolError(code="invalid_arguments", message=str(error))
                )
            try:
                response = _request(self._clients[action.app], action, arguments)
            except httpx.TransportError as error:
                raise ProviderInfrastructureError(
                    f"env0 request failed for {tool}"
                ) from error
            if response.is_server_error:
                raise ProviderInfrastructureError(
                    f"env0 {tool} returned HTTP {response.status_code}"
                )
            if not response.is_success:
                message = response.text
                if not message.strip():
                    message = f"env0 {tool} returned HTTP {response.status_code}"
                return ToolFailure(
                    error=ToolError(code="native_error", message=message)
                )
            result = _response_object(response, tool)
            ok = result.get("ok")
            if action.app == "slack" and not isinstance(ok, bool):
                raise ProviderInfrastructureError(
                    f"env0 {tool} expected a boolean 'ok' field"
                )
            if ok is False:
                message = result.get("error")
                if not isinstance(message, str) or not message.strip():
                    raise ProviderInfrastructureError(
                        f"env0 {tool} returned a rejection without an error message"
                    )
                return ToolFailure(
                    error=ToolError(code="native_error", message=message)
                )
            return ToolSuccess(payload=result)

    def state(self) -> JsonObject:
        with self._lock:
            self._require_open()
            state = {}
            for app_id, client in self._clients.items():
                result = _admin_request(client, "GET", "/_admin/state")
                if "timestamp" not in result:
                    raise ProviderInfrastructureError(
                        "env0 state has no snapshot timestamp"
                    )
                del result["timestamp"]
                state[app_id] = result
            return state

    def reset(self) -> None:
        with self._lock:
            self._require_open()
            try:
                for client in self._clients.values():
                    _reset(client)
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        with self._lock:
            resources, self._resources = self._resources, None
            if resources is not None:
                resources.close()
