"""Discover and inspect saved stages, verifying published files before presenting them."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..artifacts import artifact_revision, bundle_files
from ..bundle_manifest import BundleManifest
from ..scenarios import BundleValidationReport, ScenarioSpec, TaskSpec
from ..task_plans import TaskPlanManifest, TaskPlanReport, TaskPlans
from .artifacts import output_folders, saved_kind
from .loaders import BundleError, artifact_states, read_model

StageKind = Literal["task_plans", "evaluation_bundle"]


def stage_outputs(root: Path, kind: StageKind) -> list[Path]:
    report_kind = (
        "task_plan_validation" if kind == "task_plans" else "scenario_bundle_validation"
    )
    paths = []
    for folder, files, manifest_kind, has_scenarios in output_folders(root):
        if (
            manifest_kind == kind
            or (kind == "task_plans" and "tasks.json" in files)
            or (kind == "evaluation_bundle" and has_scenarios)
            or (
                "validation_report.json" in files
                and saved_kind(folder / "validation_report.json", root) == report_kind
            )
        ):
            paths.append(folder)
    return sorted(paths)


def scoped_outputs(root: Path, kind: StageKind, revision: str) -> list[Path]:
    paths = []
    for folder in stage_outputs(root, kind):
        try:
            if kind == "task_plans":
                source = read_model(
                    folder / "manifest.json", TaskPlanManifest
                ) or read_model(folder / "validation_report.json", TaskPlanReport)
            else:
                source = read_model(folder / "manifest.json", BundleManifest)
        except BundleError:
            # Unreadable outputs remain available in the unfiltered workspace.
            continue
        if source and source.world_revision == revision:
            paths.append(folder)
    return paths


def check_hashes(path: Path, hashes: dict[str, str]) -> None:
    for name, state in artifact_states(path, hashes).items():
        if state != "ok":
            raise BundleError(f"{name} is {state} compared with the saved manifest")


def read_plans(
    path: Path,
) -> tuple[TaskPlanManifest | None, TaskPlanReport | None, TaskPlans | None]:
    manifest = read_model(path / "manifest.json", TaskPlanManifest)
    if manifest:
        if (
            set(manifest.artifact_hashes) != {"tasks.json", "validation_report.json"}
            or artifact_revision(manifest.artifact_hashes)
            != manifest.task_plans_revision
        ):
            raise BundleError(
                "Task-plan manifest has an inconsistent revision or artifact inventory"
            )
        check_hashes(path, manifest.artifact_hashes)
    return (
        manifest,
        read_model(path / "validation_report.json", TaskPlanReport),
        read_model(path / "tasks.json", TaskPlans),
    )


@dataclass(frozen=True)
class ScenarioBundle:
    path: Path
    manifest: BundleManifest | None
    report: BundleValidationReport | None
    ids: list[str]


def read_bundle(path: Path) -> ScenarioBundle:
    manifest = read_model(path / "manifest.json", BundleManifest)
    if manifest:
        if artifact_revision(manifest.artifact_hashes) != manifest.bundle_revision:
            raise BundleError(
                "Saved bundle revision does not match its artifact hashes"
            )
        if "validation_report.json" not in manifest.artifact_hashes:
            raise BundleError("Bundle manifest is missing its validation report hash")
        check_hashes(
            path,
            {
                "validation_report.json": manifest.artifact_hashes[
                    "validation_report.json"
                ]
            },
        )
    scenarios = path / "scenarios"
    if manifest:
        if scenarios.is_symlink() or not scenarios.is_dir():
            raise BundleError("Published scenarios require a local directory")
        entries = list(scenarios.iterdir())
        if any(entry.is_symlink() for entry in entries):
            raise BundleError("Published scenarios must be local assets")
        ids = sorted(entry.name for entry in entries if entry.is_dir())
        loose_files = {
            name: digest
            for name, digest in manifest.artifact_hashes.items()
            if Path(name).parent == Path("scenarios")
        }
        if (
            ids != sorted(manifest.scenario_ids)
            or {
                entry.relative_to(path).as_posix()
                for entry in entries
                if entry.is_file()
            }
            != loose_files.keys()
        ):
            raise BundleError(
                "Saved scenario inventory differs from its published manifest"
            )
        check_hashes(path, loose_files)
    else:
        ids = sorted(
            file.parent.name
            for file in scenarios.glob("*/scenario.json")
            if file.resolve().is_relative_to(path)
        )
    return ScenarioBundle(
        path,
        manifest,
        read_model(path / "validation_report.json", BundleValidationReport),
        ids,
    )


def read_scenario(
    bundle: ScenarioBundle, selected: str
) -> tuple[Path, ScenarioSpec, TaskSpec]:
    if selected not in bundle.ids:
        raise BundleError("This scenario is unavailable in the selected bundle.")
    path = bundle.path / "scenarios" / selected
    if (
        path.is_symlink()
        or path.parent.is_symlink()
        or not path.resolve().is_relative_to(bundle.path)
    ):
        raise BundleError("Scenario directory resolves outside the bundle")
    if bundle.manifest:
        prefix = f"scenarios/{selected}/"
        hashes = {
            key.removeprefix(prefix): value
            for key, value in bundle.manifest.artifact_hashes.items()
            if key.startswith(prefix)
        }
        try:
            names = {file.relative_to(path).as_posix() for file in bundle_files(path)}
        except ValueError as error:
            raise BundleError(str(error)) from error
        if names != hashes.keys():
            raise BundleError(
                f"Saved files for {selected} differ from the published inventory"
            )
        check_hashes(path, hashes)
    scenario = read_model(path / "scenario.json", ScenarioSpec)
    task = read_model(path / "task.json", TaskSpec)
    if not scenario or not task:
        raise BundleError("The saved scenario or task instruction is missing.")
    if bundle.manifest and bundle.manifest.world_revision != scenario.world_revision:
        raise BundleError(f"Scenario {selected} refers to a different world revision")
    if selected != scenario.id or (
        scenario.id,
        scenario.family_id,
        scenario.task_plan_id,
    ) != (task.scenario_id, task.family_id, task.task_plan_id):
        raise BundleError(f"Scenario and task identities disagree in {selected}")
    return path, scenario, task
