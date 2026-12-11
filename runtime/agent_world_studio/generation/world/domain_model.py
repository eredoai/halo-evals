"""Generate a domain model using the business brief and its entity requirements."""

from typing import Self

from pydantic import ValidationInfo, model_validator

from ...config import BusinessSpec
from ...llm.client import StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import DomainModel, ModelSettings


class _GeneratedDomainModel(DomainModel):
    @model_validator(mode="after")
    def check_required_entities(self, info: ValidationInfo) -> Self:
        business = info.context
        if not isinstance(business, BusinessSpec):
            raise ValueError("Domain model generation requires the business brief")
        required = {entity.name for entity in business.entities or []}
        missing = required - self.entities.keys()
        if missing:
            raise ValueError(f"Missing required entities {sorted(missing)}")
        if not self.entities:
            raise ValueError("Infer at least one entity from the business brief")
        described = {
            entity.name
            for entity in business.entities or []
            if entity.description is not None
        }
        undescribed = (
            self.writable_fields.keys() | self.creatable_fields.keys()
        ) - described
        if undescribed:
            raise ValueError(
                f"Writable fields require an entity description for {sorted(undescribed)}"
            )
        return self


async def generate_domain_model(
    *,
    business: BusinessSpec,
    settings: ModelSettings,
    generator: StructuredGenerator,
) -> tuple[DomainModel, str]:
    prompt = render_prompt(
        __package__,
        "domain_model.jinja2",
        context=business.model_dump(
            mode="json",
            include={
                "name",
                "description",
                "industry",
                "business_activities",
                "entities",
                "policies",
            },
            exclude_none=True,
        ),
        response_model=_GeneratedDomainModel,
    )
    domain = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        response_model=_GeneratedDomainModel,
        settings=settings,
        validation_context=business,
    )
    return domain, prompt.revision
