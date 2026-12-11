"""Data for the read-only workspace pages."""

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from ..scenarios import (
    BundleValidationReport,
    ReferenceSolution,
    ScenarioValidationReport,
    VerifierSpec,
)
from ..task_plans import TaskPlanManifest, TaskPlanReport
from .artifacts import list_artifacts
from .inspectors import preview
from .loaders import (
    BundleError,
    WorldView,
    discover_worlds,
    load_fleet,
    read_model,
)
from .stages import (
    read_bundle,
    read_plans,
    read_scenario,
    scoped_outputs,
    stage_outputs,
)
from .summary import display_name, run_label

type Query = Mapping[str, str]


def selected_world(root: Path, name: str) -> Path:
    path = root / name
    if path not in discover_worlds(root) or not path.resolve().is_relative_to(root):
        raise BundleError("This world is no longer available in the workspace.")
    return path


def registry(root: Path, query: Query) -> dict:
    fleet = load_fleet(root)
    search = query.get("q", "").casefold()
    status = query.get("validation", "")
    groups = {}
    for world in fleet.worlds:
        path = world.path.relative_to(root).as_posix()
        revision = world.manifest.world_revision if world.manifest else None
        name = display_name(world)
        row = dict(
            name=name,
            path=path,
            revision=revision,
            state=world.validation_status,
            generation=run_label(world),
            issues=len(world.changed_artifacts),
        )
        groups.setdefault((name, revision or path), []).append(row)
    for path, error in fleet.unreadable.items():
        name = path.relative_to(root).as_posix()
        groups[(name, None)] = [
            dict(
                name=path.name,
                path=name,
                revision=None,
                state="needs inspection",
                generation="unavailable",
                error=error,
            )
        ]
    counts = {
        "Saved outputs": len(fleet.worlds) + len(fleet.unreadable),
        "Validated": sum(w.validation_status == "passed" for w in fleet.worlds),
        "Running": sum(
            w.run is not None and w.run.state == "running" for w in fleet.worlds
        ),
        "Need attention": len(fleet.unreadable)
        + sum(
            w.validation_status == "failed"
            or bool(w.changed_artifacts)
            or run_label(w) == "failed"
            for w in fleet.worlds
        ),
    }
    rows = []
    for copies in groups.values():
        shown = [
            w
            for w in copies
            if search in f"{w['name']} {w['path']} {w['revision'] or ''}".casefold()
            and status.lower() in ("", "all", w["state"])
        ]
        if shown:
            shown.sort(
                key=lambda w: (
                    w["generation"] == "no status",
                    len(w["path"]),
                    w["path"],
                )
            )
            rows.append(shown)
    rows.sort(key=lambda group: (group[0]["name"].casefold(), group[0]["path"]))
    return {"groups": rows, "counts": counts}


def world_view(root: Path, path: Path, world: WorldView, query: Query) -> dict:
    tab = query.get("tab", "overview")
    data = {"world": world, "tab": tab}
    if tab == "overview" and world.manifest:
        for key, kind in (("plans", "task_plans"), ("bundles", "evaluation_bundle")):
            data[key] = [
                p.relative_to(root).as_posix()
                for p in scoped_outputs(root, kind, world.manifest.world_revision)
            ]
    elif tab == "files":
        data.update(files_view(root, query, scope=path))
    elif tab == "tools" and world.tools:
        tools = world.tools.tools
        data["owners"] = sorted(
            {t.entity if t.source == "domain" else t.service_id for t in tools}
        )
        data["tools"] = [
            t
            for t in tools
            if query.get("search", "").casefold() in t.model_dump_json().casefold()
            and query.get("source", "") in ("", t.source)
            and query.get("owner", "")
            in ("", t.entity if t.source == "domain" else t.service_id)
        ]
    return data


def files_view(
    root: Path, query: Query, *, scope: Path | None = None, evaluations: bool = False
) -> dict:
    files = list_artifacts(scope or root, evaluations_only=evaluations)
    listed = [
        f
        for f in files
        if query.get("search", "").casefold() in f.name.casefold()
        and query.get("section", "") in ("", f.section)
    ]
    data = {
        "files": listed,
        "sections": sorted({f.section for f in files}),
        "scope": scope or root,
    }
    if name := query.get("file"):
        selected = next((f for f in files if f.name == name), None)
        if selected is None:
            raise BundleError("This file is unavailable in the selected view.")
        data.update(preview(selected, query))
        data["provenance"] = [
            p.relative_to(root).as_posix()
            for parent in selected.path.parents
            if parent.is_relative_to(root)
            and (p := parent / "manifest.json").is_file()
            and p.resolve().is_relative_to(root)
        ]
    return data


def stage_view(root: Path, query: Query, page: str, world: WorldView | None) -> dict:
    kind = "task_plans" if page == "plans" else "evaluation_bundle"
    if world:
        paths = (
            scoped_outputs(root, kind, world.manifest.world_revision)
            if world.manifest
            else []
        )
    else:
        paths = stage_outputs(root, kind)
    names = [p.relative_to(root).as_posix() for p in paths]
    chosen = query.get("output", names[0] if names else "")
    data = {"outputs": names, "output": chosen}
    if not chosen:
        return data
    if chosen not in names:
        raise BundleError("This output is unavailable for the selected world revision.")
    path = root / chosen
    if page == "plans":
        manifest, report, plans = read_plans(path)
        data.update(manifest=manifest, report=report)
        if plans:
            families = {f.id: f for f in plans.families}
            family = families.get(query.get("family", next(iter(families))))
            if family is None:
                raise BundleError("This task family is unavailable.")
            plan = next(
                (
                    p
                    for p in family.plans
                    if p.id == query.get("plan", family.plans[0].id)
                ),
                None,
            )
            if plan is None:
                raise BundleError("This plan is unavailable in the selected family.")
            data.update(families=list(families), family=family, plan=plan)
    else:
        bundle = read_bundle(path)
        manifest = bundle.manifest
        data.update(manifest=manifest, report=bundle.report, scenario_ids=bundle.ids)
        selected = query.get("scenario", bundle.ids[0] if bundle.ids else "")
        tab = query.get("tab", "instruction")
        data["tab"] = tab
        if selected:
            folder, scenario, task = read_scenario(bundle, selected)
            data.update(scenario=scenario, task=task)
            plan_folder = path / "task_plans"
            if (
                manifest
                and plan_folder.is_dir()
                and plan_folder.resolve().is_relative_to(path)
            ):
                embedded = read_model(plan_folder / "manifest.json", TaskPlanManifest)
                if embedded and (
                    embedded.task_plans_revision,
                    embedded.world_revision,
                ) == (manifest.task_plans_revision, manifest.world_revision):
                    data["plan_output"] = plan_folder.relative_to(root).as_posix()
            if tab in ("state", "verifier"):
                data["validation"] = read_model(
                    folder / "validation_report.json", ScenarioValidationReport
                )
            if tab == "state":
                seed = folder / "seed_data"
                if not seed.resolve().is_relative_to(folder):
                    raise BundleError("Seed directory is outside this scenario.")
                files = list_artifacts(seed)
                category = query.get("category", "Business rows")
                entries = {
                    "Business rows": [f for f in files if f.name.startswith("domain/")],
                    "Application payloads": [
                        f for f in files if f.name.startswith("applications/")
                    ],
                    "Identity mappings": [
                        f for f in files if f.name == "references.json"
                    ],
                }
                entries = entries.get(category, [])
                data.update(category=category, seed_files=entries, scope=seed)
                if entries:
                    file = next(
                        (
                            f
                            for f in entries
                            if f.name == query.get("seed", entries[0].name)
                        ),
                        None,
                    )
                    if file is None:
                        raise BundleError("This seed file is unavailable.")
                    data.update(preview(file, query))
            if tab == "verifier":
                data.update(
                    verifier=read_model(folder / "verifier.json", VerifierSpec),
                    reference=read_model(
                        folder / "reference_solution.json", ReferenceSolution
                    ),
                )
    if manifest:
        sources = load_fleet(root).worlds if world is None else [world]
        source = next(
            (
                w
                for w in sources
                if w.manifest
                and w.manifest.world_revision == manifest.world_revision
                and not w.changed_artifacts
            ),
            None,
        )
        data["source_world"] = source
    return data


def activity(root: Path, query: Query) -> dict:
    stage = query.get("stage", "worlds")
    if stage in ("plans", "scenarios"):
        kind = "task_plans" if stage == "plans" else "evaluation_bundle"
        outputs = [p.relative_to(root).as_posix() for p in stage_outputs(root, kind)]
        output = query.get("output", outputs[0] if outputs else "")
        if output and output not in outputs:
            raise BundleError("This generation output is unavailable.")
        report = None
        if output:
            model = TaskPlanReport if stage == "plans" else BundleValidationReport
            report = read_model(root / output / "validation_report.json", model)
        return {"stage": stage, "outputs": outputs, "output": output, "report": report}
    fleet = load_fleet(root)
    worlds = sorted(
        fleet.worlds,
        key=lambda w: w.run.updated_at if w.run else datetime.min.replace(tzinfo=UTC),
        reverse=True,
    )
    return {
        "stage": "worlds",
        "runs": [w for w in worlds if query.get("status", "") in ("", run_label(w))],
        "unreadable": fleet.unreadable,
    }


def compare(root: Path, query: Query) -> dict:
    worlds = {
        w.path.relative_to(root).as_posix(): w
        for w in load_fleet(root).worlds
        if w.company and w.services
    }
    names = list(worlds)
    if len(names) < 2:
        return {"candidates": names}
    left, right = query.get("left", names[0]), query.get("right", names[1])
    if left not in worlds or right not in worlds:
        raise BundleError("The selected comparison world is unavailable.")
    pair = [worlds[left], worlds[right]]
    a, b = [{(s.category, s.app) for s in w.services.services} for w in pair]
    processes = [{p.id for p in w.company.business_processes} for w in pair]
    return {
        "candidates": names,
        "left": left,
        "right": right,
        "pair": pair,
        "overlap": {
            "Shared": sorted(a & b),
            "Left only": sorted(a - b),
            "Right only": sorted(b - a),
        },
        "shared_processes": sorted(processes[0] & processes[1]),
    }
