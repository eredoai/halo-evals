"""Generate a world, task plans, and a portable scenario bundle."""

import asyncio
import tomllib
from contextlib import nullcontext
from pathlib import Path

import tomli_w

from ..artifacts import write_json, write_text
from ..config import parse_workflow_config
from ..llm.client import StructuredGenerator
from ..pipeline import generate_world
from .progress import StageProgress
from .state import generate_scenarios
from .tasks import generate_tasks


def generate(
    *,
    config: str | Path,
    output_dir: str | Path | None = None,
    bundle_name: str | None = None,
    generator: StructuredGenerator | None = None,
    progress: StageProgress = nullcontext,
) -> Path:
    """Generate a runtime-validated world and publish its plans and scenarios."""
    config_path = Path(config)
    source = config_path.read_bytes()
    workflow = parse_workflow_config(source)
    settings = workflow.world_config()
    layout = workflow.layout(config_path, output_dir=output_dir)
    destination = layout.bundle(bundle_name)
    for path in (layout.world, layout.task_plans, destination):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Generation output already exists: {path}")
    run = layout.root / "generation"
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "config.toml"
    status_path = run / "generation_status.json"
    stage = "world"
    try:
        write_json(status_path, {"stage": stage, "status": "running"})
        config_text = source.decode("utf-8")
        if settings.tasks.behavior_catalog is not None:
            catalog_copy = run / "behaviors.md"
            catalog_source = config_path.parent / settings.tasks.behavior_catalog
            write_text(catalog_copy, catalog_source.read_text(encoding="utf-8"))
            fields = tomllib.loads(config_text)
            fields["tasks"]["behavior_catalog"] = catalog_copy.name
            config_text = tomli_w.dumps(fields)
        write_text(snapshot, config_text)
        with asyncio.Runner() as runner:
            world = runner.run(
                generate_world(
                    config=snapshot,
                    output_dir=layout.world,
                    generator=generator,
                    progress=progress,
                )
            )
            stage = "task_plans"
            write_json(status_path, {"stage": stage, "status": "running"})
            plans = runner.run(
                generate_tasks(
                    config=snapshot,
                    world_path=world,
                    output_dir=layout.task_plans,
                    generator=generator,
                    progress=progress,
                )
            )
            stage = "scenarios"
            write_json(status_path, {"stage": stage, "status": "running"})
            bundle = runner.run(
                generate_scenarios(
                    config=snapshot,
                    world_path=world,
                    plans_path=plans,
                    output_dir=destination,
                    generator=generator,
                    progress=progress,
                )
            )
    except (Exception, KeyboardInterrupt, asyncio.CancelledError) as error:
        write_json(
            status_path,
            {
                "stage": stage,
                "status": "failed",
                "error": str(error) or type(error).__name__,
            },
        )
        raise
    write_json(status_path, {"stage": stage, "status": "succeeded"})
    return bundle
