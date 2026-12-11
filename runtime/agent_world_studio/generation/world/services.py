"""Discover a simulator and plan the services used by a world."""

from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import Field, ValidationInfo, model_validator

from ...app_providers import AppProvider, get_provider
from ...config import BusinessApplications, BusinessSpec
from ...llm.client import StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import (
    CompanySpec,
    ContractModel,
    JsonObject,
    ModelSettings,
    NonBlankText,
    ResolvedProviderConfig,
    ServiceRelationship,
    ServiceSpec,
    ServicesSpec,
)


@dataclass(frozen=True)
class ServiceDiscovery:
    provider: AppProvider
    provider_config: ResolvedProviderConfig
    required: set[str]
    app_mapping: dict[str, str]
    available_apps: dict[str, str]


@dataclass(frozen=True)
class PlannedServices:
    services: ServicesSpec
    provider_config: ResolvedProviderConfig
    warnings: list[str]
    prompt_revision: str


def discover_services(applications: BusinessApplications) -> ServiceDiscovery:
    """Discover usable apps and validate pins before requesting a service plan."""
    provider = get_provider(applications.provider)
    apps = {
        app.app_id: app.description
        for app in provider.list_apps()
        if app.capabilities.custom_seeding
        and app.capabilities.tool_execution
        and app.capabilities.state_inspection
        and app.capabilities.reset
        and app.capabilities.session_isolation
    }
    if not apps:
        raise ValueError(f"Provider {provider.id!r} has no usable apps")
    categories = applications.categories
    app_mapping = {
        category: entry.app
        for category, entry in categories.items()
        if entry.app is not None
    }
    for category, app_id in app_mapping.items():
        if app_id not in apps:
            raise ValueError(
                f"Category {category!r} names unavailable app {app_id!r} on {provider.id}"
            )

    required = {category for category, entry in categories.items() if entry.required}
    pinned_required = [
        app for category, app in app_mapping.items() if category in required
    ]
    if len(set(pinned_required)) != len(pinned_required):
        raise ValueError("Required application categories must map to distinct apps")
    if categories and len(app_mapping) == len(categories):
        apps = {}  # The pins already name every app the planner needs to consider.
    return ServiceDiscovery(
        provider=provider,
        provider_config=ResolvedProviderConfig(
            provider=provider.id, version=provider.version
        ),
        required=required,
        app_mapping=app_mapping,
        available_apps=apps,
    )


class _ServiceDraft(ContractModel):
    id: NonBlankText
    app: NonBlankText
    category: NonBlankText
    purpose: NonBlankText


class _ServicesDraft(ContractModel):
    services: Annotated[list[_ServiceDraft], Field(min_length=1)]
    relationships: list[ServiceRelationship] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_services(self, info: ValidationInfo) -> Self:
        ids = {service.id for service in self.services}
        if len(ids) != len(self.services):
            raise ValueError("Service IDs must be unique")
        for relationship in self.relationships:
            unknown = {relationship.source, relationship.target} - ids
            if unknown:
                raise ValueError(
                    f"Relationship references unknown service IDs {sorted(unknown)}"
                )

        discovery = info.context
        if not isinstance(discovery, ServiceDiscovery):
            raise ValueError("Service plan validation requires the provider catalog")
        categories = {service.category for service in self.services}
        missing = discovery.required - categories
        if missing:
            raise ValueError(
                f"Missing required application categories {sorted(missing)}"
            )
        for service in self.services:
            pinned = discovery.app_mapping.get(service.category)
            if pinned is not None:
                if service.app != pinned:
                    raise ValueError(
                        f"Category {service.category!r} is pinned to {pinned!r}"
                    )
            elif service.app not in discovery.available_apps:
                raise ValueError(
                    f"App {service.app!r} is unavailable for category {service.category!r}"
                )
        if len(categories) != len(self.services):
            raise ValueError("Choose one app per application category")
        if len({service.app for service in self.services}) != len(self.services):
            raise ValueError("Choose only one service per resolved provider app")
        return self


async def generate_services(
    *,
    business: BusinessSpec,
    company: CompanySpec,
    discovery: ServiceDiscovery,
    settings: ModelSettings,
    generator: StructuredGenerator,
) -> PlannedServices:
    context: JsonObject = {
        "business": business.model_dump(
            mode="json",
            include={"description", "industry", "business_activities", "applications"},
            exclude_none=True,
        ),
        "company": company.model_dump(
            mode="json",
            include={"name", "departments", "business_processes", "policies"},
        ),
        "available_apps": discovery.available_apps,
    }
    prompt = render_prompt(
        __package__, "services.jinja2", context=context, response_model=_ServicesDraft
    )
    draft = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        response_model=_ServicesDraft,
        settings=settings,
        validation_context=discovery,
    )
    services = [
        ServiceSpec(
            id=service.id,
            category=service.category,
            provider=discovery.provider.id,
            app=service.app,
            purpose=service.purpose,
        )
        for service in draft.services
    ]
    app_ids = sorted({service.app for service in services})
    optional = {
        category
        for category, entry in business.applications.categories.items()
        if not entry.required
    }
    skipped = optional - {service.category for service in services}
    return PlannedServices(
        services=ServicesSpec(
            services=services,
            relationships=draft.relationships,
            provider_seed_schema=discovery.provider.seed_schema(app_ids),
        ),
        provider_config=discovery.provider_config,
        warnings=[
            f"Optional application category {category!r} was not selected."
            for category in sorted(skipped)
        ],
        prompt_revision=prompt.revision,
    )
