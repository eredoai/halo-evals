"""Own and dispatch to the two isolated stores for one world session."""

from __future__ import annotations

import sqlite3
from contextlib import ExitStack, closing
from copy import deepcopy
from types import TracebackType
from typing import Self, TypedDict

from ..app_providers import get_provider
from ..app_providers.contracts import (
    ProviderSession,
    ToolError,
    ToolFailure,
    ToolResult,
)
from ..models import (
    DomainModel,
    DomainToolDefinition,
    DomainToolSpec,
    JsonObject,
    ProviderToolSpec,
    ResolvedProviderConfig,
    ServicesSpec,
    ToolCatalog,
    ToolSpec,
)
from .domain_store import DomainRows, create_domain_store, read_domain_rows
from .domain_tools import DomainToolRegistry


class WorldState(TypedDict):
    domain: DomainRows
    provider: JsonObject


class WorldSessionClosed(RuntimeError):
    """The session has released its business and provider state."""


class WorldRuntime:
    """Reusable runtime configuration and compiled business tools for a world."""

    def __init__(
        self,
        domain: DomainModel,
        definitions: list[DomainToolDefinition],
        services: ServicesSpec,
        config: ResolvedProviderConfig,
        *,
        paginate_search: bool = True,
        inline_inputs: bool = True,
    ) -> None:
        self._domain = domain
        self._business = DomainToolRegistry(
            domain,
            definitions,
            paginate_search=paginate_search,
            inline_inputs=inline_inputs,
        )
        self._services = services
        self._config = config
        self._provider = get_provider(config.provider)
        if self._provider.version != config.version:
            raise ValueError(
                f"Provider {config.provider!r} requires revision {config.version!r}"
            )
        if any(service.provider != config.provider for service in services.services):
            raise ValueError(
                "World services must use the provider in provider_config.json"
            )

    @property
    def domain(self) -> DomainModel:
        return self._domain.model_copy(deep=True)

    @property
    def services(self) -> ServicesSpec:
        return self._services.model_copy(deep=True)

    def discover_catalog(self) -> ToolCatalog:
        """Derive the catalog from an initialized world with empty state."""
        with (
            closing(create_domain_store(self._domain)),
            closing(
                self._provider.create(self._config, self._services.services, {})
            ) as apps,
        ):
            return self._active_catalog(apps)

    def open_session(
        self,
        catalog: ToolCatalog,
        *,
        domain_seed: DomainRows | None = None,
        provider_seed: JsonObject | None = None,
    ) -> WorldSession:
        return WorldSession(self, catalog, domain_seed, provider_seed)

    def _active_catalog(self, apps: ProviderSession) -> ToolCatalog:
        native = apps.tools()
        if len({tool.name for tool in native}) != len(native):
            raise ValueError("Provider returned duplicate native tool names")
        tools: list[ToolSpec] = list(self._business.tools())
        for service in self._services.services:
            tools.extend(
                ProviderToolSpec(
                    id=f"{service.id}.{tool.name}",
                    source="provider",
                    service_id=service.id,
                    native_name=tool.name,
                    description=tool.description,
                    parameters=tool.parameters,
                    returns=tool.returns,
                )
                for tool in native
                if tool.app_id == service.app
            )
        return ToolCatalog(tools=sorted(tools, key=lambda tool: tool.id))

    def _verify_catalog(self, approved: ToolCatalog, apps: ProviderSession) -> None:
        active = self._active_catalog(apps)
        domain = {
            tool.id: tool for tool in active.tools if isinstance(tool, DomainToolSpec)
        }
        provider = {
            (tool.service_id, tool.native_name): tool
            for tool in active.tools
            if isinstance(tool, ProviderToolSpec)
        }
        for tool in approved.tools:
            if isinstance(tool, ProviderToolSpec):
                available = provider.get((tool.service_id, tool.native_name))
            else:
                available = domain.get(tool.id)
            if available is None:
                raise ValueError(
                    f"Approved tool {tool.id!r} is unavailable in the active runtime"
                )
            # The bundle can give an available provider operation a custom ID and description.
            if (
                available.model_copy(
                    update={"id": tool.id, "description": tool.description}
                )
                != tool
            ):
                raise ValueError(
                    f"Approved tool {tool.id!r} has an incompatible runtime schema"
                )


class WorldSession:
    """Hold one working SQLite connection and one provider session until close."""

    def __init__(
        self,
        runtime: WorldRuntime,
        catalog: ToolCatalog,
        domain_seed: DomainRows | None,
        provider_seed: JsonObject | None,
    ) -> None:
        self._runtime = runtime
        self._catalog = catalog.model_copy(deep=True)
        self._tools = {tool.id: tool for tool in self._catalog.tools}
        self._trace: list[JsonObject] = []
        self._seed = deepcopy(domain_seed) if domain_seed is not None else {}
        with ExitStack() as ownership:
            self._db: sqlite3.Connection | None = ownership.enter_context(
                closing(create_domain_store(runtime._domain, self._seed))
            )
            self._apps = ownership.enter_context(
                closing(
                    runtime._provider.create(
                        runtime._config,
                        runtime._services.services,
                        deepcopy(provider_seed) if provider_seed is not None else {},
                    )
                )
            )
            runtime._verify_catalog(self._catalog, self._apps)
            ownership.pop_all()

    def __enter__(self) -> Self:
        self._connection()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def tools(self) -> list[ToolSpec]:
        self._connection()
        return [tool.model_copy(deep=True) for tool in self._catalog.tools]

    def execute(self, tool: str, args: JsonObject) -> ToolResult:
        db = self._connection()
        spec = self._tools.get(tool)
        if spec is None:
            return ToolFailure(
                error=ToolError(code="unknown_tool", message=f"Unknown tool {tool!r}")
            )
        if isinstance(spec, ProviderToolSpec):
            result = self._apps.execute(spec.native_name, args)
        else:
            result = self._runtime._business.execute(db, tool, args)
        if result.success:
            self._trace.append(
                {
                    "tool_id": tool,
                    "arguments": deepcopy(args),
                    "result": deepcopy(result.payload),
                }
            )
        return result

    @property
    def trace(self) -> list[JsonObject]:
        """Successful scoped tool calls in this attempt, with their public results."""
        return deepcopy(self._trace)

    def state(self) -> WorldState:
        return {
            "domain": read_domain_rows(self._connection(), self._runtime._domain),
            "provider": self._apps.state(),
        }

    def reset(self) -> None:
        previous = self._connection()
        try:
            with ExitStack() as ownership:
                db = ownership.enter_context(
                    closing(create_domain_store(self._runtime._domain, self._seed))
                )
                self._apps.reset()
                self._runtime._verify_catalog(self._catalog, self._apps)
                previous.close()
                self._db = db
                self._trace.clear()
                ownership.pop_all()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        db, self._db = self._db, None
        if db is not None:
            try:
                db.close()
            finally:
                self._apps.close()

    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            raise WorldSessionClosed("World session is closed")
        return self._db
