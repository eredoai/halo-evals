"""Identify task operations from the exact approved catalog used by replay."""

from dataclasses import dataclass

from ...models import (
    CompanySpec,
    DomainModel,
    DomainToolSpec,
    JsonObject,
    ProviderToolSpec,
    ServicesSpec,
    ToolCatalog,
    ToolSpec,
)
from ...runtime.world import WorldDefinition


def essential_readers(groups: list[set[str]]) -> set[str]:
    candidates = set().union(*groups)
    for tool in sorted(
        candidates, key=lambda name: (sum(name in group for group in groups), name)
    ):
        if all(group & (candidates - {tool}) for group in groups):
            candidates.remove(tool)
    return candidates


@dataclass(frozen=True)
class PlanningContracts:
    """A private copy of the world data used across a set of plan checks."""

    company: CompanySpec
    domain: DomainModel
    services: ServicesSpec
    catalog: ToolCatalog

    @classmethod
    def from_world(cls, world: WorldDefinition) -> "PlanningContracts":
        return cls(world.company, world.domain, world.services, world.catalog)


def _properties(schema: JsonObject) -> dict:
    properties = schema.get("properties", {})
    return properties if isinstance(properties, dict) else {}


def _object_parameter(parameters: JsonObject, name: str) -> JsonObject:
    schema = _properties(parameters)[name]
    # World formats 1 and 2 publish nested argument objects in $defs.
    if isinstance(schema, dict) and isinstance(ref := schema.get("$ref"), str):
        definitions = parameters.get("$defs")
        if ref.startswith("#/$defs/") and isinstance(definitions, dict):
            schema = definitions.get(ref.removeprefix("#/$defs/"))
    return schema if isinstance(schema, dict) and schema.get("type") == "object" else {}


class ToolCapabilities:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._tools = tools

    def read_field(self, entity: str, field: str) -> list[str]:
        return [
            tool.id
            for tool in self._tools
            if isinstance(tool, DomainToolSpec)
            and tool.entity == entity
            and _properties(tool.parameters).keys() == {"id"}
            and field in _properties(tool.returns)
        ]

    def creation_schemas(self, entity: str) -> dict[str, JsonObject]:
        result = {}
        for tool in self._tools:
            if not isinstance(tool, DomainToolSpec) or tool.entity != entity:
                continue
            props = _properties(tool.parameters)
            if props.keys() == {"values"}:
                if schema := _object_parameter(tool.parameters, "values"):
                    result[tool.id] = schema
        return result

    def create_record(self, entity: str, fields: set[str]) -> list[str]:
        return [
            name
            for name, schema in self.creation_schemas(entity).items()
            if set(schema.get("required", [])) <= fields <= _properties(schema).keys()
        ]

    def update_field(self, entity: str, field: str) -> list[str]:
        result = []
        for tool in self._tools:
            if not isinstance(tool, DomainToolSpec) or tool.entity != entity:
                continue
            props = _properties(tool.parameters)
            if props.keys() != {"id", "changes"}:
                continue
            changes = _object_parameter(tool.parameters, "changes")
            if field in _properties(changes):
                required = changes.get("required", [])
                if isinstance(required, list) and set(required) <= {field}:
                    result.append(tool.id)
        return result

    def read_evidence(self, service_id: str) -> list[str]:
        return self._provider_operations(
            service_id,
            {
                "gmail_get_email_by_id": {"message_id"},
                "slack_get_channel_messages": {"channel"},
                "slack_list_channel_messages": {"channel"},
            },
        )

    def send_email(self, service_id: str) -> list[str]:
        return self._provider_operations(
            service_id, {"gmail_send_email": {"to", "subject", "body"}}
        )

    def search_email(self, service_id: str) -> list[str]:
        return self._provider_operations(
            service_id,
            {
                "gmail_find_email": {"query", "max_results"},
                "gmail_list_emails": {"query", "max_results"},
            },
        )

    def post_slack(self, service_id: str, *, threaded: bool) -> list[str]:
        fields = {"channel", "text"}
        shapes = {"slack_send_channel_message": fields}
        if threaded:
            fields.add("thread_ts")
            shapes["slack_reply_to_channel_message"] = fields
        return self._provider_operations(service_id, shapes)

    def reply_email(self, service_id: str) -> list[str]:
        return self._provider_operations(
            service_id, {"gmail_reply_to_email": {"message_id", "body"}}
        )

    def _provider_operations(
        self, service_id: str, shapes: dict[str, set[str]]
    ) -> list[str]:
        result = []
        for tool in self._tools:
            if not isinstance(tool, ProviderToolSpec) or tool.service_id != service_id:
                continue
            fields = shapes.get(tool.native_name)
            required = tool.parameters.get("required", [])
            if (
                fields
                and fields <= _properties(tool.parameters).keys()
                and isinstance(required, list)
                and set(required) <= fields
            ):
                result.append(tool.id)
        return result
