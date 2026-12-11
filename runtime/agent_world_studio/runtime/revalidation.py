"""Replay saved scenarios against their pinned task plans in a fresh bundle."""

from pathlib import Path
from shutil import copyfile

from ..artifacts import write_json
from ..chronology import ChronologyViolation
from ..config import parse_world_config
from ..scenarios import InfeasibleScenario, RevalidationReport
from ..verification.replay import validate_replays
from .bundle import begin_bundle, load_bundle, publish_bundle, write_scenario


def revalidate_scenarios(
    *, bundle_path: str | Path, output_dir: str | Path, config: str | Path | None = None
) -> Path:
    source = Path(bundle_path).resolve()
    output = Path(output_dir).resolve()
    if output.is_relative_to(source):
        raise ValueError("Output must be outside its input artifacts")
    bundle = load_bundle(source)
    if config is not None:
        parse_world_config(Path(config).read_bytes())
    report = bundle.report
    report.source_bundle_revision = bundle.manifest.bundle_revision
    report.status = "unverified"
    replay = RevalidationReport()
    report.revalidation = replay
    report.published_by_behavior = dict.fromkeys(report.published_by_behavior, 0)
    passed_families = set()
    root = begin_bundle(
        world_path=source / "world", plans_path=source / "task_plans", output_dir=output
    )
    try:
        if "background.json" in bundle.manifest.artifact_hashes:
            copyfile(source / "background.json", root / "background.json")
        write_json(root / "validation_report.json", report)
        for key in bundle.manifest.scenario_ids:
            replay.attempted += 1
            item = bundle.scenario(key)
            try:
                item.validation_report = validate_replays(bundle.world, item)
            except (ChronologyViolation, InfeasibleScenario) as error:
                replay.rejections[key] = str(error)
                replay.failed += 1
            else:
                write_scenario(root, item)
                replay.passed += 1
                passed_families.add(item.scenario.family_id)
                if item.plan.behavior_id:
                    report.published_by_behavior[item.plan.behavior_id] += 1
            write_json(root / "validation_report.json", report)
        if not replay.passed:
            raise InfeasibleScenario("No scenarios passed offline revalidation")
        if replay.passed < 10 or len(passed_families) < 3:
            warning = "Stage 03 release evidence requires at least ten accepted scenarios across three families."
            if warning not in report.warnings:
                report.warnings.append(warning)
        report.status = "passed"
        return publish_bundle(root, report)
    except (Exception, KeyboardInterrupt) as error:
        replay.failed = replay.attempted - replay.passed
        report.status = "failed"
        report.errors.append(str(error) or type(error).__name__)
        write_json(root / "validation_report.json", report)
        raise
