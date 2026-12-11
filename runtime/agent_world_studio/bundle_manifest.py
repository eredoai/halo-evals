"""Versioned index of a portable evaluation bundle."""

from typing import Literal
from pydantic import Field
from .models import ContractModel, Sha256Digest, Slug


class BundleManifest(ContractModel):
    kind: Literal["evaluation_bundle"] = "evaluation_bundle"
    format_version: Literal[1] = 1
    world_revision: Sha256Digest
    task_plans_revision: Sha256Digest
    bundle_revision: Sha256Digest
    scenario_ids: list[Slug] = Field(min_length=1)
    artifact_hashes: dict[str, Sha256Digest]
    provider_versions: dict[str, str]
    runtime_version: str
    status: Literal["passed"] = "passed"
