"""Publish and load portable, content-checked scenario bundles."""

import json
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..artifacts import (
    artifact_revision,
    bundle_files,
    check_new_output,
    digest_json,
    hash_file,
    write_json,
    write_text,
)
from ..bundle_manifest import BundleManifest
from ..chronology import check_chronology, validate_rules
from ..initial_state import bound_record, check_seeded_initial_state
from ..generation.tasks.validation import (
    load_task_plans,
    resolve_policies,
    validate_tasks,
)
from ..models import EntityName, ScaleSpec
from ..scenarios import (
    BundleValidationReport,
    EmailSent,
    RealizedBranch,
    ReferenceSolution,
    ScenarioArtifacts,
    ScenarioSpec,
    ScenarioValidationReport,
    TaskSpec,
    VerifierSpec,
    WorldBackground,
)
from ..task_plans import (
    WriteIntent,
    RecordPresent,
    ResponseSent,
    TaskPlan,
    TaskPlanManifest,
)
from .session import WorldSession
from .world import WorldDefinition, load_world


def _inside(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if (
        not path.is_relative_to(root.resolve())
        or Path(name).as_posix() != name
        or ".." in Path(name).parts
        or Path(name).is_absolute()
    ):
        raise ValueError(f"Invalid bundle-relative asset {name!r}")
    return path


def containing_bundle(input_path: Path) -> Path | None:
    """Identify the published bundle that owns a world or plan directory."""
    source = input_path.resolve()
    manifest = source.parent / "manifest.json"
    if source.name in {"world", "task_plans"} and manifest.is_file():
        metadata = json.loads(manifest.read_bytes())
        if isinstance(metadata, dict) and metadata.get("kind") == "evaluation_bundle":
            return source.parent
    return None


def begin_bundle(*, world_path: Path, plans_path: Path, output_dir: Path) -> Path:
    world_path, plans_path = Path(world_path), Path(plans_path)
    world = load_world(world_path)
    _, plans = load_task_plans(world, plans_path)
    inputs = [containing_bundle(path) or path for path in (world_path, plans_path)]
    root = check_new_output(output_dir, inputs)
    for source, folder, hashes in (
        (world_path, "world", world.manifest.artifact_hashes),
        (plans_path, "task_plans", plans.artifact_hashes),
    ):
        destination = root / folder
        destination.mkdir()
        for name in [*hashes, "manifest.json"]:
            target = _inside(destination, name)
            target.parent.mkdir(exist_ok=True, parents=True)
            copyfile(_inside(source, name), target)
    validate_tasks(world_path=root / "world", plans_path=root / "task_plans")
    (root / "scenarios").mkdir()
    return root


def write_scenario(root: Path, artifacts: ScenarioArtifacts) -> None:
    destination = root / "scenarios" / artifacts.scenario.id
    if destination.exists():
        raise ValueError(f"Duplicate scenario ID {destination.name!r}")
    with TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / artifacts.scenario.id
        rows = folder / "seed_data" / "domain"
        apps = folder / "seed_data" / "applications"
        rows.mkdir(parents=True)
        apps.mkdir()
        for entity, records in artifacts.domain_rows.items():
            path = _inside(rows, f"{entity}.jsonl")
            write_text(
                path,
                "".join(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    for row in records
                ),
            )
        write_json(apps / "provider.json", artifacts.provider_seed)
        write_json(folder / "seed_data" / "references.json", artifacts.references)
        for filename, model in (
            ("scenario", artifacts.scenario),
            ("task", artifacts.task),
            ("verifier", artifacts.verifier),
            ("reference_solution", artifacts.reference_solution),
            ("validation_report", artifacts.validation_report),
        ):
            write_json(folder / f"{filename}.json", model)
        folder.rename(destination)


def _inventory(root: Path, scenario_id: str | None = None) -> dict[str, str]:
    hashes = {}
    if scenario_id is None:
        files = bundle_files(root)
    else:
        folders = [
            root / "world",
            root / "task_plans",
            root / "scenarios" / scenario_id,
        ]
        if any(path.is_symlink() for path in [root / "scenarios", *folders]):
            raise ValueError("Bundle assets must be local files")
        files = (p for subtree in folders for p in bundle_files(subtree))
        for path in root.iterdir():
            if path.is_symlink():
                raise ValueError("Bundle assets must be local files")
            if path.is_file() and path.name != "manifest.json":
                hashes[path.name] = hash_file(path)
    for path in files:
        name = path.relative_to(root).as_posix()
        if name != "manifest.json":
            hashes[name] = hash_file(path)
    return hashes


def publish_bundle(root: Path, report: BundleValidationReport) -> Path:
    if (root / "manifest.json").exists():
        raise FileExistsError("Bundle already published")
    if report.status != "passed" or report.published_count < 1:
        raise ValueError("Only a passed scenario collection can be published")
    write_json(root / "validation_report.json", report)
    world = load_world(root / "world")
    plans = TaskPlanManifest.model_validate_json(
        (root / "task_plans/manifest.json").read_bytes()
    )
    files = _inventory(root)
    manifest = BundleManifest(
        world_revision=world.manifest.world_revision,
        provider_versions=world.manifest.provider_versions,
        runtime_version=world.manifest.runtime_version,
        task_plans_revision=plans.task_plans_revision,
        scenario_ids=_scenario_ids(root),
        artifact_hashes=files,
        bundle_revision=artifact_revision(files),
    )
    _load_contents(root, manifest)
    write_json(root / "manifest.json", manifest)
    return root


class EvaluationBundle:
    def __init__(
        self,
        world: WorldDefinition,
        manifest: BundleManifest,
        scenarios: dict[str, ScenarioArtifacts],
        report: BundleValidationReport,
        background: WorldBackground | None = None,
    ):
        self.world = world
        self._manifest = manifest
        self._scenarios = scenarios
        self._report = report
        self._background = background

    @property
    def background(self) -> WorldBackground | None:
        return (
            self._background.model_copy(deep=True)
            if self._background is not None
            else None
        )

    @property
    def report(self) -> BundleValidationReport:
        return self._report.model_copy(deep=True)

    @property
    def manifest(self) -> BundleManifest:
        return self._manifest.model_copy(deep=True)

    def scenario(self, scenario_id: str) -> ScenarioArtifacts:
        if scenario_id not in self._scenarios:
            raise ValueError(f"Unknown scenario {scenario_id!r}")
        return self._scenarios[scenario_id].model_copy(deep=True)

    def open_session(self, scenario_id: str) -> WorldSession:
        scenario = self.scenario(scenario_id)
        return self.world.open_session(
            domain_seed=scenario.domain_rows,
            provider_seed=scenario.provider_seed,
            allowed_tool_ids=scenario.task.allowed_tool_ids,
        )


def _read_scenario(
    folder: Path, definition: ScenarioSpec, plan: TaskPlan
) -> ScenarioArtifacts:
    seed = folder / "seed_data"
    domain: dict[EntityName, list] = {}
    for path in sorted((seed / "domain").glob("*.jsonl")):
        domain[path.stem] = [
            json.loads(line) for line in path.read_bytes().splitlines()
        ]
    return ScenarioArtifacts(
        scenario=definition,
        plan=plan,
        task=TaskSpec.model_validate_json((folder / "task.json").read_bytes()),
        verifier=VerifierSpec.model_validate_json(
            (folder / "verifier.json").read_bytes()
        ),
        reference_solution=ReferenceSolution.model_validate_json(
            (folder / "reference_solution.json").read_bytes()
        ),
        validation_report=ScenarioValidationReport.model_validate_json(
            (folder / "validation_report.json").read_bytes()
        ),
        domain_rows=domain,
        provider_seed=json.loads((seed / "applications/provider.json").read_bytes()),
        references=json.loads((seed / "references.json").read_bytes()),
    )


def _check_policy_bindings(
    world: WorldDefinition, plan: TaskPlan, item: ScenarioArtifacts
) -> None:
    policies = resolve_policies(world, plan)
    bindings = item.verifier.policy_assertions
    if set(bindings) != set(plan.policy_ids):
        raise ValueError(f"Verifier policy IDs disagree with task plan {plan.id!r}")
    if not policies:
        return

    reply = next(
        intent
        for intent in plan.outcome_intents
        if isinstance(intent, ResponseSent) and intent.reply_to_role
    )
    role = reply.reply_to_role
    try:
        message_id = item.references["roles"][role]
        resource = item.references["applications"][role]
        mailbox = item.provider_seed["gmail"]
        messages = (
            mailbox["users"]["default"]["messages"]
            if item.verifier.provider == "env0"
            else mailbox["messages"]
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing seeded reply evidence for role {role!r}") from error
    if (
        not isinstance(resource, dict)
        or not isinstance(message_id, str)
        or resource.get("resource") != "gmail_message"
        or resource.get("service_id") != reply.service_id
        or resource.get("id") != message_id
        or not isinstance(messages, list)
    ):
        raise ValueError(f"Invalid seeded reply evidence for role {role!r}")
    originals = [
        m for m in messages if isinstance(m, dict) and m.get("id") == message_id
    ]
    if len(originals) != 1:
        raise ValueError(f"Expected one original Gmail message for reply role {role!r}")
    sender_name = "sender" if item.verifier.provider == "env0" else "from_"
    thread_key = "threadId" if item.verifier.provider == "env0" else "thread_id"
    if (
        not isinstance(originals[0].get(thread_key), str)
        or not originals[0][thread_key].strip()
    ):
        raise ValueError(
            f"Original message for policy reply role {role!r} lacks a stable thread ID"
        )
    assertions = {a.id: a for a in item.verifier.assertions}
    for policy in policies:
        if policy.text not in item.task.instruction:
            raise ValueError(
                f"Public task is missing the saved text for policy {policy.id!r}"
            )
        check = assertions[bindings[policy.id]]
        if (
            not isinstance(check, EmailSent)
            or check.reply_to_message_id != message_id
            or check.recipient != originals[0].get(sender_name)
        ):
            raise ValueError(
                f"Policy {policy.id!r} does not check a reply to the seeded message and its sender"
            )


def _check_realized_branch(plan: TaskPlan, item: ScenarioArtifacts) -> None:
    branch = item.scenario.branch
    if branch is None:
        return
    effect = next(
        (e for e in plan.outcome_intents if isinstance(e, WriteIntent) and e.condition),
        None,
    )
    if effect is None:
        raise ValueError(f"Unconditional plan {plan.id!r} declares a realized branch")
    source = effect.condition.source
    record = next(
        r
        for r in plan.initial_conditions
        if isinstance(r, RecordPresent) and r.role == source.role
    )
    row = bound_record(record, item.references, item.domain_rows)
    if source.field not in row:
        raise ValueError(f"Missing realized branch source for {plan.id!r}")
    expected = RealizedBranch.from_effect(effect, row[source.field])
    if digest_json(branch.model_dump(mode="json")) != digest_json(
        expected.model_dump(mode="json")
    ):
        raise ValueError(
            f"Realized branch disagrees with the task plan or seeded record for {plan.id!r}"
        )


def _scenario_ids(root: Path) -> list[str]:
    return sorted(path.name for path in (root / "scenarios").iterdir() if path.is_dir())


def _load_contents(
    root: Path, manifest: BundleManifest, scenario_id: str | None = None
) -> EvaluationBundle:
    if scenario_id is None and _scenario_ids(root) != sorted(manifest.scenario_ids):
        raise ValueError("Scenario inventory differs from bundle manifest")
    world = load_world(root / "world")
    plans, plans_manifest = load_task_plans(world, root / "task_plans")
    if (
        manifest.world_revision != world.manifest.world_revision
        or manifest.task_plans_revision != plans_manifest.task_plans_revision
        or manifest.provider_versions != world.manifest.provider_versions
        or manifest.runtime_version != world.manifest.runtime_version
    ):
        raise ValueError("World or task-plan revision differs from bundle manifest")
    plan_index = {(f.id, p.id): p for f in plans.families for p in f.plans}
    background = None
    if "background.json" in manifest.artifact_hashes:
        background = WorldBackground.model_validate_json(
            (root / "background.json").read_bytes()
        )
        scale = world.company.scale or ScaleSpec()
        if background.world_revision != manifest.world_revision or (
            len(background.customers),
            len(background.employees),
            len(background.events),
        ) != (scale.customers or 0, scale.employees or 0, scale.events or 0):
            raise ValueError(
                "Background population differs from its world revision or scale"
            )
    report = BundleValidationReport.model_validate_json(
        (root / "validation_report.json").read_bytes()
    )
    validate_rules(report.chronology, world.domain)
    scenarios = {}
    for key in manifest.scenario_ids if scenario_id is None else [scenario_id]:
        folder = root / "scenarios" / key
        definition = ScenarioSpec.model_validate_json(
            (folder / "scenario.json").read_bytes()
        )
        plan = plan_index.get((definition.family_id, definition.task_plan_id))
        if plan is None:
            raise ValueError(f"Scenario {key!r} references an unknown task plan")
        item = _read_scenario(folder, definition, plan)
        if background is not None:
            for entity, shared_rows in background.domain_rows.items():
                by_id = {
                    record_id: row
                    for row in item.domain_rows.get(entity, [])
                    if isinstance(record_id := row.get("id"), str)
                }
                if any(by_id.get(row["id"]) != row for row in shared_rows):
                    raise ValueError(
                        f"Scenario {key} differs from the shared background for {entity}"
                    )
        task = item.task
        if (
            definition.id != key
            or task.scenario_id != key
            or definition.world_revision != manifest.world_revision
            or (task.family_id, task.task_plan_id)
            != (definition.family_id, definition.task_plan_id)
            or item.verifier.provider not in manifest.provider_versions
            or task.allowed_tool_ids != plan.allowed_tool_ids
            or task.required_tool_ids != plan.required_tool_ids
        ):
            raise ValueError(f"Scenario {key!r} disagrees with its task plan or world")
        state = {
            "domain": item.domain_rows,
            "provider": item.provider_seed,
            "references": item.references,
        }
        if definition.state_revision != digest_json(
            state
        ) or definition.verifier_revision != digest_json(
            item.verifier.model_dump(mode="json")
        ):
            raise ValueError(f"Invalid state or verifier revision for scenario {key!r}")
        _check_policy_bindings(world, plan, item)
        if [
            e.body_match for e in plan.outcome_intents if isinstance(e, ResponseSent)
        ] != [
            a.body_match for a in item.verifier.assertions if isinstance(a, EmailSent)
        ]:
            raise ValueError(
                f"Email grading differs from the published task plan for {key!r}"
            )
        _check_realized_branch(plan, item)
        check_seeded_initial_state(
            item, world.domain, item.domain_rows, item.provider_seed
        )
        if [rule.model_dump_json() for rule in definition.chronology] != [
            rule.model_dump_json() for rule in report.chronology
        ]:
            raise ValueError(
                f"Scenario chronology differs from authored rules for {key!r}"
            )
        observed = check_chronology(
            report.chronology,
            definition.clock,
            item.domain_rows,
            item.verifier.provider,
            item.provider_seed,
        )
        if item.validation_report.chronology != observed:
            raise ValueError(
                f"Chronology evidence disagrees with seeded records for {key!r}"
            )
        replays = item.validation_report.replays
        evidence = {replay.case: replay.score for replay in replays}
        expected_scores = {
            "reference": 1,
            "no_op": 0,
            "wrong_outcome": 0,
            "unrelated_mutation": 0,
        }
        general = plan.behavior_kind == "general"
        if general != (item.verifier.general is not None):
            raise ValueError(f"Verifier format disagrees with the plan for {key!r}")
        if not item.reference_solution.side_effect_actions:
            if not general:
                raise ValueError(f"Missing unrelated mutation control for {key!r}")
            del expected_scores["unrelated_mutation"]
        if plan.behavior_kind == "search":
            expected_scores.update(older_thread=0, other_topic=0)
        if (
            item.validation_report.status != "passed"
            or len(replays) != len(expected_scores)
            or evidence != expected_scores
        ):
            raise ValueError(f"Incomplete replay evidence for scenario {key!r}")
        assertion_ids = item.verifier.assertion_ids
        for replay in replays:
            if [
                a.id for a in replay.assertions
            ] != assertion_ids or replay.score != int(
                all(a.passed for a in replay.assertions)
            ):
                raise ValueError(
                    f"Assertion evidence disagrees with {replay.case!r} score for {key!r}"
                )
        scenarios[key] = item
    revalidation = report.revalidation
    if scenario_id is None:
        published = Counter(
            item.plan.behavior_id
            for item in scenarios.values()
            if item.plan.behavior_id
        )
        if Counter(report.published_by_behavior) != published:
            raise ValueError(
                "Published behavior counts disagree with the bundle inventory"
            )
    if revalidation is not None and (
        report.source_bundle_revision is None
        or revalidation.attempted > report.accepted
        or revalidation.attempted != revalidation.passed + revalidation.failed
        or revalidation.failed != len(revalidation.rejections)
        or not revalidation.rejections.keys().isdisjoint(manifest.scenario_ids)
        or not revalidation.rejections.keys().isdisjoint(report.rejections)
    ):
        raise ValueError("Revalidation report disagrees with published scenarios")
    if (
        report.status != "passed"
        or report.published_count != len(manifest.scenario_ids)
        or report.attempted != report.accepted + report.rejected
        or report.rejected != len(report.rejections)
        or not report.rejections.keys().isdisjoint(manifest.scenario_ids)
        or any(
            item.scenario.family_id not in report.families
            for item in scenarios.values()
        )
        or (
            scenario_id is None
            and report.published_count == report.accepted
            and set(report.families)
            != {item.scenario.family_id for item in scenarios.values()}
        )
    ):
        raise ValueError("Bundle validation report disagrees with published scenarios")
    return EvaluationBundle(world, manifest, scenarios, report, background)


def load_bundle(
    path: str | Path,
    *,
    scenario_id: str | None = None,
    expected_revision: str | None = None,
) -> EvaluationBundle:
    """Verify the full publication, or its shared assets and one selected scenario."""
    root = Path(path).resolve()
    if (root / "manifest.json").is_symlink():
        raise ValueError("Bundle manifest must be a local file")
    manifest = BundleManifest.model_validate_json(
        _inside(root, "manifest.json").read_bytes()
    )
    if artifact_revision(manifest.artifact_hashes) != manifest.bundle_revision:
        raise ValueError("Invalid bundle revision")
    if expected_revision is not None and manifest.bundle_revision != expected_revision:
        raise ValueError("Bundle revision differs from the requested revision")
    hashes = manifest.artifact_hashes
    if scenario_id is not None:
        if scenario_id not in manifest.scenario_ids:
            raise ValueError(f"Unknown scenario {scenario_id!r}")
        prefixes = ("world/", "task_plans/", f"scenarios/{scenario_id}/")
        hashes = {
            name: digest
            for name, digest in hashes.items()
            if name.startswith(prefixes) or "/" not in name
        }
    # Check membership as well as hashes: every file the loader may consume must be pinned.
    if hashes != _inventory(root, scenario_id):
        raise ValueError(
            "Bundle file inventory or artifact hashes do not match its manifest"
        )
    return _load_contents(root, manifest, scenario_id)
