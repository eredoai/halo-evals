"""Generate a company profile and apply the supplied business requirements."""

import re
import unicodedata
from hashlib import sha256

from ...config import BusinessSpec
from ...llm.client import StructuredGenerator
from ...llm.rendering import render_prompt
from ...models import CompanyProfile, CompanySpec, ModelSettings


def company_id(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or f"world_{sha256(name.encode('utf-8')).hexdigest()[:12]}"


async def generate_company(
    *,
    business: BusinessSpec,
    settings: ModelSettings,
    generator: StructuredGenerator,
) -> tuple[CompanySpec, str]:
    prompt = render_prompt(
        __package__,
        "company.jinja2",
        context=business.model_dump(mode="json", exclude_none=True),
        response_model=CompanyProfile,
    )
    profile = await generator.generate(
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        response_model=CompanyProfile,
        settings=settings,
    )
    company = CompanySpec(
        **profile.model_dump(),
        company_id=company_id(business.name),
        policies=business.policies,
        scale=business.scale,
    )
    return company, prompt.revision
