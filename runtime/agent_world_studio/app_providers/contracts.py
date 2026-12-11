"""Contracts for discovering and using application simulators."""

from typing import Annotated, Literal, Protocol

from pydantic import Field, JsonValue

from ..models import (
    ContractModel,
    JsonObject,
    NonBlankText,
    ResolvedProviderConfig,
    ServiceSpec,
)


class ProviderCapabilities(ContractModel):
    custom_seeding: bool = False
    tool_execution: bool = False
    state_inspection: bool = False
    reset: bool = False
    session_isolation: bool = False


class AppToolSpec(ContractModel):
    app_id: NonBlankText
    name: NonBlankText
    description: NonBlankText
    parameters: JsonObject
    returns: JsonObject | None = None
    requires_apps: list[NonBlankText] = Field(default_factory=list)


class AppSpec(ContractModel):
    app_id: NonBlankText
    provider: NonBlankText
    name: NonBlankText
    description: NonBlankText
    categories: list[NonBlankText]
    capabilities: ProviderCapabilities
    seed_schema: JsonObject | None = None
    tools: list[AppToolSpec]


class ToolError(ContractModel):
    code: NonBlankText
    message: NonBlankText


class ToolSuccess(ContractModel):
    success: Literal[True] = True
    payload: JsonValue


class ToolFailure(ContractModel):
    success: Literal[False] = False
    error: ToolError


ToolResult = Annotated[ToolSuccess | ToolFailure, Field(discriminator="success")]


class ProviderSessionClosed(RuntimeError):
    """Raised when using a closed session."""


class ProviderInfrastructureError(RuntimeError):
    """The simulator could not reliably execute or report the requested operation."""


class ProviderSession(Protocol):
    """Owns the observable state of one simulator session."""

    def tools(self) -> list[AppToolSpec]: ...

    def execute(self, tool: str, args: JsonObject) -> ToolResult: ...

    def state(self) -> JsonObject: ...

    def reset(self) -> None:
        """Restore the initial state or close the session if restoration fails."""
        ...

    def close(self) -> None:
        """Release this session's resources. Safe to call more than once."""
        ...


class AppProvider(Protocol):
    """Discovers apps and opens sessions for selected services."""

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> str: ...

    def list_apps(self) -> list[AppSpec]: ...

    def seed_schema(self, app_ids: list[str]) -> JsonObject:
        """Describe the shared native seed for the selected apps."""
        ...

    def create(
        self,
        config: ResolvedProviderConfig,
        services: list[ServiceSpec],
        seed: JsonObject,
    ) -> ProviderSession: ...
