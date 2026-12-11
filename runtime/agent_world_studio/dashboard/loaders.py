"""Read generated world bundles without modifying them."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from ..artifacts import hash_file
from ..models import (
    CompanySpec,
    ContractModel,
    DomainModel,
    ResolvedProviderConfig,
    RunStatus,
    ServicesSpec,
    ToolCatalog,
    ValidationReport,
    WorldManifest,
)
from ..runtime.world import REQUIRED_RUNTIME_ARTIFACTS, world_revision
from .artifacts import FileSignature, file_signature, output_folders

ArtifactState = Literal["ok", "changed", "missing"]


class BundleError(Exception):
    """A bundle file exists but does not match its contract."""


@dataclass(frozen=True)
class WorldView:
    """A bundle as it exists on disk. Artifacts that are not written yet are None."""

    path: Path
    run: RunStatus | None
    manifest: WorldManifest | None
    company: CompanySpec | None
    services: ServicesSpec | None
    domain: DomainModel | None
    provider_config: ResolvedProviderConfig | None
    validation: ValidationReport | None
    files: tuple[str, ...]
    artifact_states: dict[str, ArtifactState]
    tools: ToolCatalog | None = None

    @property
    def validation_status(self) -> str:
        if self.validation is not None:
            return self.validation.status
        return self.manifest.status if self.manifest is not None else "unverified"

    @property
    def changed_artifacts(self) -> tuple[str, ...]:
        """Artifacts listed in the manifest that are missing or no longer match their hash."""
        return tuple(
            name for name, state in self.artifact_states.items() if state != "ok"
        )


@dataclass(frozen=True)
class Fleet:
    """Every bundle under a root, plus the ones that could not be read."""

    worlds: list[WorldView]
    unreadable: dict[Path, str]


def discover_worlds(root: Path) -> list[Path]:
    """Find worlds while leaving downstream manifests to their own inspectors."""
    return sorted(
        folder
        for folder, files, kind, has_scenarios in output_folders(root)
        if kind == "world"
        or (
            kind is None
            and not has_scenarios
            and "tasks.json" not in files
            and ("run_status.json" in files or "manifest.json" in files)
        )
    )


def load_fleet(root: Path, *, selected: Path | None = None) -> Fleet:
    worlds: list[WorldView] = []
    unreadable: dict[Path, str] = {}
    if selected is None:
        paths = discover_worlds(root)
    elif selected.is_relative_to(root) and (
        (selected / "run_status.json").is_file()
        or (selected / "manifest.json").is_file()
    ):
        paths = [selected]
    else:
        paths = []
    for path in paths:
        try:
            worlds.append(load_world(path))
        except (BundleError, OSError) as error:
            unreadable[path] = str(error)
    return Fleet(worlds, unreadable)


def load_world(path: Path) -> WorldView:
    manifest = read_model(path / "manifest.json", WorldManifest)
    validation = read_model(path / "validation_report.json", ValidationReport)
    company = read_model(path / "company.json", CompanySpec)
    provider_config = read_model(path / "provider_config.json", ResolvedProviderConfig)
    if manifest is not None:
        if manifest.status == "passed" and (
            missing := REQUIRED_RUNTIME_ARTIFACTS - manifest.artifact_hashes.keys()
        ):
            raise BundleError(
                f"Runtime manifest omits required hashes: {', '.join(sorted(missing))}"
            )
        if world_revision(manifest.artifact_hashes) != manifest.world_revision:
            raise BundleError("World revision does not match its artifact hashes")
        if validation is not None and validation.status != manifest.status:
            raise BundleError("Manifest status does not match validation_report.json")
        if company is not None and company.company_id != manifest.world_id:
            raise BundleError("World ID does not match the saved company")
        if provider_config is not None and manifest.provider_versions != {
            provider_config.provider: provider_config.version
        }:
            raise BundleError(
                "Manifest provider revision does not match provider_config.json"
            )
    return WorldView(
        path=path,
        run=read_model(path / "run_status.json", RunStatus),
        manifest=manifest,
        company=company,
        services=read_model(path / "services.json", ServicesSpec),
        domain=read_model(path / "domain_model.json", DomainModel),
        provider_config=provider_config,
        validation=validation,
        files=tuple(sorted(item.name for item in path.iterdir() if item.is_file())),
        artifact_states=artifact_states(
            path, manifest.artifact_hashes if manifest else {}
        ),
        tools=read_model(path / "tools.json", ToolCatalog),
    )


def read_model[Model: ContractModel](path: Path, model: type[Model]) -> Model | None:
    if not path.resolve().is_relative_to(path.parent.resolve()):
        raise BundleError(f"{path.name}: artifact resolves outside the bundle")
    try:
        return _parse_model(path, model, file_signature(path))
    except FileNotFoundError:
        return None
    except ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        raise BundleError(
            f"{path.name}: {location or 'file'}: {first['msg']}"
        ) from error
    except OSError as error:
        raise BundleError(f"{path.name}: {error.strerror}") from error


@lru_cache(maxsize=128)
def _parse_model[Model: ContractModel](
    path: Path, model: type[Model], signature: FileSignature
) -> Model:
    return model.model_validate_json(path.read_bytes())


@lru_cache(maxsize=1024)
def _digest(path: Path, signature: FileSignature) -> str:
    return hash_file(path)


def artifact_states(path: Path, hashes: dict[str, str]) -> dict[str, ArtifactState]:
    states: dict[str, ArtifactState] = {}
    for name, expected in hashes.items():
        artifact = path / name
        if not artifact.resolve().is_relative_to(path.resolve()):
            raise BundleError(f"{name}: artifact resolves outside the bundle")
        if not artifact.exists():
            states[name] = "missing"
        elif _digest(artifact, file_signature(artifact)) != expected:
            states[name] = "changed"
        else:
            states[name] = "ok"
    return states
