"""Propose business tools using the domain model and the trusted write allowlist."""

from typing import Annotated, Self

from pydantic import Field, ValidationInfo, model_validator

from ...llm.client import StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import ContractModel, DomainModel, DomainToolDefinition, ModelSettings
from ...runtime.domain_tools import validate_tool_definitions


class _DomainToolsDraft(ContractModel):
    tools: Annotated[list[DomainToolDefinition], Field(min_length=1)]

    @model_validator(mode="after")
    def check_tools(self, info: ValidationInfo) -> Self:
        domain = info.context
        if not isinstance(domain, DomainModel):
            raise ValueError("Business tool generation requires the domain model")
        validate_tool_definitions(domain, self.tools)
        covered: dict[str, set[str]] = {}
        for tool in self.tools:
            if tool.operation == "update":
                covered.setdefault(tool.entity, set()).update(tool.write_fields)
        missing = sorted(
            f"{entity}.{field}"
            for entity, fields in domain.writable_fields.items()
            for field in fields
            if field not in covered.get(entity, ())
        )
        if missing:
            raise ValueError(
                f"Propose update tools for these writable fields: {', '.join(missing)}"
            )
        missing_create = set(domain.creatable_fields) - {
            t.entity for t in self.tools if t.operation == "create"
        }
        if missing_create:
            raise ValueError(f"Propose creation tools for {sorted(missing_create)}")
        return self


async def generate_domain_tools(
    *,
    domain: DomainModel,
    settings: ModelSettings,
    generator: StructuredGenerator,
) -> tuple[list[DomainToolDefinition], str]:
    prompt = render_prompt(
        __package__,
        "domain_tools.jinja2",
        context={
            "domain_model": domain.model_dump(
                mode="json", exclude={"writable_fields", "creatable_fields"}
            ),
            "writable_fields": domain.writable_fields,
            "creatable_fields": domain.creatable_fields,
        },
        response_model=_DomainToolsDraft,
    )
    draft = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        response_model=_DomainToolsDraft,
        settings=settings,
        validation_context=domain,
    )
    return draft.tools, prompt.revision
