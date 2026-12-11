"""Load immutable world bundles and verify their pinned runtime inputs."""

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from ..models import (
    CompanySpec,
    DomainModel,
    JsonObject,
    ResolvedProviderConfig,
    ServicesSpec,
    ToolCatalog,
    ValidationReport,
    WorldManifest,
)
from .domain_store import DomainRows
from .domain_tools import parse_domain_tool_definitions
from .session import WorldRuntime, WorldSession

REQUIRED_RUNTIME_ARTIFACTS = frozenset(
    {
        "company.json",
        "domain_model.json",
        "domain_tools.jsonl",
        "services.json",
        "provider_config.json",
        "tools.json",
        "validation_report.json",
    }
)


def world_revision(hashes: dict[str, str]) -> str:
    content = {
        name: digest
        for name, digest in hashes.items()
        if name != "validation_report.json"
    }
    index = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return sha256(index.encode("utf-8")).hexdigest()


class WorldDefinition:
    """A saved world whose runtime sessions share the same tool catalog."""

    def __init__(
        self,
        manifest: WorldManifest,
        company: CompanySpec,
        runtime: WorldRuntime,
        catalog: ToolCatalog,
    ) -> None:
        self._manifest = manifest
        self._company = company
        self._runtime = runtime
        self._catalog = catalog

    @property
    def manifest(self) -> WorldManifest:
        return self._manifest.model_copy(deep=True)

    @property
    def company(self) -> CompanySpec:
        return self._company.model_copy(deep=True)

    @property
    def domain(self) -> DomainModel:
        return self._runtime.domain

    @property
    def services(self) -> ServicesSpec:
        return self._runtime.services

    @property
    def catalog(self) -> ToolCatalog:
        return self._catalog.model_copy(deep=True)

    def open_session(
        self,
        *,
        domain_seed: DomainRows | None = None,
        provider_seed: JsonObject | None = None,
        allowed_tool_ids: list[str] | None = None,
    ) -> WorldSession:
        catalog = self._catalog
        if allowed_tool_ids is not None:
            selected = set(allowed_tool_ids)
            if len(selected) != len(allowed_tool_ids):
                raise ValueError("Duplicate tool IDs in task allowlist")
            unknown = selected.difference(tool.id for tool in catalog.tools)
            if unknown:
                raise ValueError(
                    f"Task requests tools outside the world catalog: {sorted(unknown)}"
                )
            catalog = ToolCatalog(
                tools=[tool for tool in catalog.tools if tool.id in selected]
            )
        return self._runtime.open_session(
            catalog, domain_seed=domain_seed, provider_seed=provider_seed
        )


def load_world(path: str | Path) -> WorldDefinition:
    """Read a world bundle and validate its manifest, file hashes, and provider revision."""
    root = Path(path).resolve()
    manifest = WorldManifest.model_validate_json((root / "manifest.json").read_bytes())
    installed_version = version("agent-world-studio")
    if manifest.runtime_version != installed_version:
        raise ValueError(
            f"World requires runtime {manifest.runtime_version!r}, installed {installed_version!r}"
        )
    missing = REQUIRED_RUNTIME_ARTIFACTS - manifest.artifact_hashes.keys()
    if missing:
        raise ValueError(f"World bundle is missing runtime artifacts {sorted(missing)}")
    if manifest.status in ("failed", "skipped"):
        raise ValueError(f"World bundle has validation status {manifest.status!r}")
    artifacts: dict[str, bytes] = {}
    for name, digest in manifest.artifact_hashes.items():
        artifact = (root / name).resolve()
        if not artifact.is_relative_to(root):
            raise ValueError(f"World artifact {name!r} resolves outside the bundle")
        content = artifact.read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(
                f"World artifact {name!r} does not match its manifest hash"
            )
        artifacts[name] = content
    if world_revision(manifest.artifact_hashes) != manifest.world_revision:
        raise ValueError("World revision does not match the manifest artifact hashes")
    report = ValidationReport.model_validate_json(artifacts["validation_report.json"])
    if report.status != manifest.status:
        raise ValueError("Manifest status does not match validation_report.json")

    company = CompanySpec.model_validate_json(artifacts["company.json"])
    if company.company_id != manifest.world_id:
        raise ValueError("World ID does not match the saved company ID")
    config = ResolvedProviderConfig.model_validate_json(
        artifacts["provider_config.json"]
    )
    if manifest.provider_versions != {config.provider: config.version}:
        raise ValueError(
            "Manifest provider revision does not match provider_config.json"
        )

    runtime = WorldRuntime(
        DomainModel.model_validate_json(artifacts["domain_model.json"]),
        parse_domain_tool_definitions(artifacts["domain_tools.jsonl"]),
        ServicesSpec.model_validate_json(artifacts["services.json"]),
        config,
        paginate_search=manifest.format_version >= 2,
        inline_inputs=manifest.format_version >= 3,
    )
    catalog = ToolCatalog.model_validate_json(artifacts["tools.json"])
    return WorldDefinition(manifest, company, runtime, catalog)
