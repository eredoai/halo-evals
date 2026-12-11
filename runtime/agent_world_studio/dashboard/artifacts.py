"""Read-only inspection of saved artifacts, including contracts from later stages."""

import json
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import JsonValue


@dataclass(frozen=True)
class Artifact:
    path: Path
    name: str
    section: str
    size: int


type FileSignature = tuple[int, int, int, int, int]


def file_signature(path: Path) -> FileSignature:
    """Distinguish atomic replacements and in-place changes across live refreshes."""
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size


def saved_kind(path: Path, root: Path) -> str | None:
    """Read the envelope discriminator; leave malformed files available for inspection."""
    if not path.resolve().is_relative_to(root):
        return None
    try:
        return _kind(path, file_signature(path))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


@lru_cache(maxsize=256)
def _kind(path: Path, signature: FileSignature) -> str | None:
    value = json.loads(path.read_bytes())
    kind = value.get("kind") if isinstance(value, dict) else None
    return kind if isinstance(kind, str) else None


def output_folders(
    root: Path,
) -> Iterator[tuple[Path, list[str], str | None, bool]]:
    """Discover output folders without traversing published scenario seed trees."""
    resolved_root = root.resolve()
    for folder, children, files in root.walk():
        kind = (
            saved_kind(folder / "manifest.json", resolved_root)
            if "manifest.json" in files
            else None
        )
        has_scenarios = "scenarios" in children and (
            kind == "evaluation_bundle"
            or {"world", "task_plans"}.issubset(children)
            or any((folder / "scenarios").glob("*/scenario.json"))
        )
        children[:] = [
            name
            for name in children
            if not name.startswith(".") and not (name == "scenarios" and has_scenarios)
        ]
        yield folder, files, kind, has_scenarios


def is_evaluation_run(folder: Path, files: list[str]) -> bool:
    if "config.json" not in files:
        return False
    if folder.name.startswith(("inspect-ai-", "halo-", "verifiers-v1-")):
        return True
    for name, fields in (
        ("config.json", {"scenario_ids", "bundle", "backend"}),
        ("results.json", {"episodes", "bundle_revision", "backend", "harness"}),
        ("failure.json", {"backend"}),
    ):
        path = folder / name
        if name not in files or not path.resolve().is_relative_to(folder):
            continue
        try:
            value = json.loads(path.read_bytes())
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and (
            value.get("kind") == "evaluation_run" or fields <= value.keys()
        ):
            return True
    return False


def _under_evaluations(root: Path, path: Path) -> bool:
    parts = (root.name, *path.relative_to(root).parts)
    # A published bundle can itself be named "eval".
    return "evaluations" in parts or ("eval" in parts and "bundles" not in parts)


def artifact_section(path: Path, root: Path) -> str:
    """Classify the documented artifact paths without interpreting future schemas."""
    parts = (root.name, *path.relative_to(root).parts)
    if "seed_data" in parts:
        return "Environment data"
    if (
        path.name in {"verifier.json", "reference_solution.json"}
        or "negative_tests" in parts
        or (
            path.name == "validation_report.json"
            and (path.parent / "scenario.json").is_file()
        )
    ):
        return "Verifiers"
    if _under_evaluations(root, path):
        return "Evaluations"
    if path.name in {"manifest.json", "validation_report.json"}:
        kind = saved_kind(path, root)
        if (
            kind in {"task_plans", "task_plan_validation"}
            or (path.parent / "tasks.json").is_file()
        ):
            return "Tasks"
        if (
            kind in {"evaluation_bundle", "scenario_bundle_validation"}
            or (path.parent / "scenarios").is_dir()
        ):
            return "Scenario bundle"
    if path.name in {
        "tasks.json",
        "task.json",
        "scenario.json",
        "families.jsonl",
        "plans.jsonl",
    }:
        return "Tasks"
    return "World artifacts"


def visible_artifact(root: Path, name: str) -> Path | None:
    relative = Path(name)
    if (
        relative.as_posix() != name
        or relative.is_absolute()
        or relative.suffix == ".tmp"
        or any(part.startswith(".") for part in relative.parts)
    ):
        return None
    path = root / relative
    if (
        path.parent.resolve() == path.parent
        and path.resolve().is_relative_to(root)
        and path.is_file()
    ):
        return path
    return None


def list_artifacts(root: Path, *, evaluations_only: bool = False) -> list[Artifact]:
    """Inventory regular files contained in the selected workspace."""
    root = root.resolve()
    if not root.is_dir():
        return []
    artifacts = []
    run_folders: set[Path] = set()

    def folders() -> Iterator[tuple[Path, list[str]]]:
        if evaluations_only:
            for folder, files, _, _ in output_folders(root):
                yield folder, files
        else:
            for folder, children, files in root.walk():
                children[:] = [name for name in children if not name.startswith(".")]
                yield folder, files

    for folder, files in folders():
        if folder.parent in run_folders or is_evaluation_run(folder, files):
            run_folders.add(folder)
        if (
            evaluations_only
            and folder not in run_folders
            and not _under_evaluations(root, folder)
        ):
            continue
        for name in files:
            relative = (folder / name).relative_to(root).as_posix()
            if (path := visible_artifact(root, relative)) is None:
                continue
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            section = (
                "Evaluations" if folder in run_folders else artifact_section(path, root)
            )
            if stat.S_ISREG(info.st_mode) and (
                not evaluations_only or section == "Evaluations"
            ):
                artifacts.append(
                    Artifact(
                        path,
                        relative,
                        section,
                        info.st_size,
                    )
                )
    return sorted(artifacts, key=lambda item: item.name)


def read_json(path: Path) -> JsonValue:
    return json.loads(path.read_bytes())


def read_jsonl_page(
    path: Path,
    *,
    query: str = "",
    page: int = 0,
    page_size: int = 50,
) -> tuple[list[JsonValue], int]:
    """Scan JSONL without retaining the whole dataset. Report corrupt lines explicitly."""
    return _jsonl_page(path, file_signature(path), query.casefold(), page, page_size)


@lru_cache(maxsize=16)
def _jsonl_page(
    path: Path,
    signature: FileSignature,
    query: str,
    page: int,
    page_size: int,
) -> tuple[list[JsonValue], int]:
    rows: list[JsonValue] = []
    total = 0
    start = page * page_size
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path.name}, line {line_number}: {error.msg}"
                ) from error
            if query and query not in json.dumps(value, ensure_ascii=False).casefold():
                continue
            if start <= total < start + page_size:
                rows.append(value)
            total += 1
    return rows, total


def json_collections(value: JsonValue) -> dict[str, list[JsonValue]]:
    """Expose nested provider collections by their actual JSON paths."""
    if isinstance(value, list):
        return {"$": value}
    collections: dict[str, list[JsonValue]] = {}

    def visit(item: JsonValue, path: str) -> None:
        if isinstance(item, list):
            collections[path] = item
        elif isinstance(item, dict):
            if item and all(isinstance(child, dict) for child in item.values()):
                collections[path] = [
                    {"Record key": name, "Value": child} for name, child in item.items()
                ]
            for name, child in item.items():
                visit(child, f"{path}.{name}")

    visit(value, "$")
    return collections
