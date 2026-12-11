"""Derived labels, timing and integrity rows for world inspection."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from ..models import (
    GenerationStage,
    RunStatus,
)
from .loaders import WorldView

RunLabel = Literal["running", "succeeded", "failed", "no status"]
StepState = Literal["done", "active", "failed", "pending", "skipped"]
ArtifactRowState = Literal[
    "ok", "changed", "missing", "not hashed", "not generated yet"
]

STEP_LABELS = (
    "Company",
    "Services",
    "Domain model",
    "Business tools",
    "Runtime",
    "Artifacts",
)
_STAGE_STEP: dict[GenerationStage, int] = {
    "company_and_discovery": 0,
    "company_discovery_and_domain": 0,
    "services": 1,
    "domain_model": 2,
    "domain_tools": 3,
    "runtime": 4,
    "writing_artifacts": 5,
}

# The manifest and runtime artifacts expected in a finished world.
EXPECTED_ARTIFACTS = (
    "manifest.json",
    "company.json",
    "services.json",
    "provider_config.json",
    "domain_model.json",
    "domain_tools.jsonl",
    "tools.json",
    "validation_report.json",
)


@dataclass(frozen=True)
class StageStep:
    label: str
    state: StepState


@dataclass(frozen=True)
class ArtifactRow:
    name: str
    state: ArtifactRowState


def run_label(world: WorldView) -> RunLabel:
    return world.run.state if world.run else "no status"


def display_name(world: WorldView) -> str:
    if world.company is not None:
        return world.company.name
    if world.manifest is not None:
        return world.manifest.world_id
    return world.path.name


def stage_steps(run: RunStatus, files: tuple[str, ...]) -> list[StageStep]:
    """Place a run on the generation steps for the artifacts it produces."""
    current = _STAGE_STEP[run.stage]
    optional_artifacts = {
        2: "domain_model.json",
        3: "domain_tools.jsonl",
        4: "tools.json",
    }
    steps = []
    for index, label in enumerate(STEP_LABELS):
        passed = run.state == "succeeded" or index < current
        if (
            passed
            and index in optional_artifacts
            and optional_artifacts[index] not in files
        ):
            state: StepState = "skipped"
        elif passed:
            state = "done"
        elif index == current:
            state = "active" if run.state == "running" else "failed"
        else:
            state = "pending"
        steps.append(StageStep(label, state))
    return steps


def run_progress(run: RunStatus) -> float:
    if run.state == "succeeded":
        return 1.0
    in_progress = 0.5 if run.state == "running" else 0.0
    return (_STAGE_STEP[run.stage] + in_progress) / len(STEP_LABELS)


def elapsed(run: RunStatus, now: datetime) -> timedelta:
    """A running generation is measured up to now; a finished one up to its last update."""
    return (now if run.state == "running" else run.updated_at) - run.started_at


def format_duration(delta: timedelta) -> str:
    seconds = max(int(delta.total_seconds()), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def artifact_rows(world: WorldView) -> list[ArtifactRow]:
    """List the specified artifacts, then any other files, with their integrity state."""
    rows = []
    for name in EXPECTED_ARTIFACTS:
        hashed = world.artifact_states.get(name)
        if hashed is not None:
            state: ArtifactRowState = hashed
        elif name in world.files:
            state = "not hashed"
        else:
            state = "not generated yet"
        rows.append(ArtifactRow(name, state))
    rows.extend(
        ArtifactRow(name, "not hashed")
        for name in world.files
        if name not in EXPECTED_ARTIFACTS
    )
    return rows
