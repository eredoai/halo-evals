"""In-process adapter for the pinned AutomationBench simulator."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache
from inspect import Parameter, getdoc, signature
from threading import RLock
from typing import Annotated, get_type_hints

from automationbench import WorldState
from automationbench.tools import ALL_TOOLS
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    create_model,
)

from ..models import JsonObject, ResolvedProviderConfig, ServiceSpec
from .revisions import AUTOMATIONBENCH
from .contracts import (
    AppSpec,
    AppToolSpec,
    ProviderCapabilities,
    ProviderSession,
    ProviderSessionClosed,
    ToolError,
    ToolFailure,
    ToolResult,
    ToolSuccess,
)

# These named actions can call OpenAI when an API key is present.
_EXTERNAL_ACTIONS = {
    "chatgpt_send_prompt",
    "chatgpt_conversation",
    "chatgpt_chat_completion_memory",
}
_COMPANION_APPS = {"google_drive_find_multiple_files": ("google_sheets",)}
_JSON_OBJECT = TypeAdapter(JsonObject, config=ConfigDict(allow_inf_nan=False))


def _check_property_json(value: str) -> str:
    _JSON_OBJECT.validate_json(value)
    return value


_HubSpotPropertyJson = Annotated[
    str,
    AfterValidator(_check_property_json),
    Field(description="Additional properties encoded as a JSON object."),
]


@dataclass(frozen=True)
class _Action:
    spec: AppToolSpec
    arguments: type[BaseModel]
    call: Callable[..., str]


@cache
def _native_actions() -> dict[str, list[Callable[..., str]]]:
    # AutomationBench's runner also matches the longest app ID prefix.
    app_ids = sorted(WorldState.model_fields.keys() - {"meta"}, key=len, reverse=True)
    actions: dict[str, list[Callable[..., str]]] = {}
    for action in ALL_TOOLS:
        name = action.__name__
        if name in _EXTERNAL_ACTIONS:
            continue
        for app_id in app_ids:
            if name.startswith(f"{app_id}_"):
                actions.setdefault(app_id, []).append(action)
                break
    return actions


@cache
def _app_actions(app_id: str) -> dict[str, _Action]:
    actions = {}
    for action in _native_actions()[app_id]:
        name = action.__name__
        hints = get_type_hints(action)
        if app_id == "hubspot" and "additional_properties_json" in hints:
            hints["additional_properties_json"] = _HubSpotPropertyJson | None
        fields = {
            key: (
                hints[key],
                ... if parameter.default is Parameter.empty else parameter.default,
            )
            for key, parameter in signature(action).parameters.items()
            if key != "world"
        }
        arguments = create_model(
            name,
            __config__=ConfigDict(
                strict=True,
                extra="forbid",
                allow_inf_nan=False,
                hide_input_in_errors=True,
            ),
            **fields,
        )
        actions[name] = _Action(
            spec=AppToolSpec(
                app_id=app_id,
                name=name,
                description=getdoc(action) or name,
                parameters=arguments.model_json_schema(),
                requires_apps=list(_COMPANION_APPS.get(name, ())),
            ),
            arguments=arguments,
            call=action,
        )
    return actions


class AutomationBenchProvider:
    id = "automationbench"
    version = AUTOMATIONBENCH.revision

    def list_apps(self) -> list[AppSpec]:
        apps = []
        for app_id in sorted(_native_actions()):
            state_type = WorldState.model_fields[app_id].annotation
            name = state_type.__name__.removesuffix("State")
            description = (getdoc(state_type) or name).splitlines()[0]
            apps.append(
                AppSpec(
                    app_id=app_id,
                    provider=self.id,
                    name=name,
                    description=description,
                    categories=[],
                    capabilities=ProviderCapabilities(
                        custom_seeding=True,
                        tool_execution=True,
                        state_inspection=True,
                        reset=True,
                        session_isolation=True,
                    ),
                    tools=[
                        action.spec.model_copy(deep=True)
                        for action in _app_actions(app_id).values()
                    ],
                )
            )
        return apps

    def seed_schema(self, app_ids: list[str]) -> JsonObject:
        return _state_model(_selected_fields(app_ids)).model_json_schema()

    def create(
        self,
        config: ResolvedProviderConfig,
        services: list[ServiceSpec],
        seed: JsonObject,
    ) -> ProviderSession:
        if config.provider != self.id:
            raise ValueError(f"Expected config for {self.id}, got {config.provider!r}")
        if config.version != self.version:
            raise ValueError(
                f"Expected {self.id} revision {self.version}, got {config.version!r}"
            )
        for service in services:
            if service.provider != self.id:
                raise ValueError(
                    f"Service {service.id!r} must use the {self.id} provider"
                )

        selected = _selected_fields([service.app for service in services])
        if not isinstance(seed, dict):
            raise ValueError("AutomationBench seed must be a JSON object")
        unexpected = seed.keys() - selected
        if unexpected:
            raise ValueError(
                f"AutomationBench seed contains unselected sections: {sorted(unexpected)}"
            )

        baseline = _state_model(selected).model_validate_json(
            json.dumps(seed, allow_nan=False)
        )
        actions = {
            name: action
            for app_id in sorted(selected - {"meta"})
            for name, action in _app_actions(app_id).items()
            if selected.issuperset(action.spec.requires_apps)
        }
        return _AutomationBenchSession(baseline, actions)


def _selected_fields(app_ids: list[str]) -> frozenset[str]:
    unknown = set(app_ids) - _native_actions().keys()
    if unknown:
        raise ValueError(f"Unsupported AutomationBench apps: {sorted(unknown)}")
    return frozenset(("meta", *app_ids))


@lru_cache
def _state_model(selected: frozenset[str]) -> type[BaseModel]:
    fields = {
        name: (field.annotation, field)
        for name, field in WorldState.model_fields.items()
        if name in selected
    }
    return create_model(
        "AutomationBenchSeed", __config__=WorldState.model_config, **fields
    )


class _AutomationBenchSession:
    def __init__(self, baseline: BaseModel, actions: dict[str, _Action]) -> None:
        self._baseline: BaseModel | None = baseline
        self._world: BaseModel | None = baseline.model_copy(deep=True)
        self._actions = actions
        self._lock = RLock()

    def tools(self) -> list[AppToolSpec]:
        with self._lock:
            self._require_world()
            return [
                action.spec.model_copy(deep=True) for action in self._actions.values()
            ]

    def execute(self, tool: str, args: JsonObject) -> ToolResult:
        with self._lock:
            world = self._require_world()
            action = self._actions.get(tool)
            if action is None:
                return ToolFailure(
                    error=ToolError(
                        code="unknown_tool", message=f"Unknown tool {tool!r}"
                    )
                )

            try:
                arguments = action.arguments.model_validate_json(
                    json.dumps(args, allow_nan=False)
                )
            except (TypeError, ValueError) as error:
                return ToolFailure(
                    error=ToolError(code="invalid_arguments", message=str(error))
                )

            # Upstream labels gmail_star_messages as read_bulk even though it modifies messages.
            working = world.model_copy(deep=True)
            try:
                raw = action.call(
                    world=working, **arguments.model_dump(exclude_unset=True)
                )
            except ValueError as error:
                return ToolFailure(
                    error=ToolError(code="native_error", message=str(error))
                )

            result: JsonObject = json.loads(raw)
            error = result.get("error")
            if result.pop("success", True) is not True or error is not None:
                message = (
                    error
                    or result.get("message")
                    or f"AutomationBench reported {tool!r} failed"
                )
                return ToolFailure(
                    error=ToolError(code="native_error", message=str(message))
                )
            successful = ToolSuccess(payload=result)
            self._world = working
            return successful

    def state(self) -> JsonObject:
        with self._lock:
            return self._require_world().model_dump(mode="json")

    def reset(self) -> None:
        with self._lock:
            baseline = self._baseline
            if baseline is None:
                raise ProviderSessionClosed("AutomationBench session is closed")
            self._world = None
            try:
                self._world = baseline.model_copy(deep=True)
            finally:
                if self._world is None:
                    self.close()

    def close(self) -> None:
        with self._lock:
            self._world = None
            self._baseline = None

    def _require_world(self) -> BaseModel:
        if self._world is None:
            raise ProviderSessionClosed("AutomationBench session is closed")
        return self._world
