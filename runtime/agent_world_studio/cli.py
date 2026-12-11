"""Generate, validate, and inspect worlds, task plans, and evaluation scenarios."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import JsonValue

from .app_providers import ProviderUnavailable, get_provider, list_providers
from .app_providers.contracts import ProviderInfrastructureError
from .generation.progress import console_progress


def _list_providers(_: argparse.Namespace) -> JsonValue:
    return [provider.model_dump(mode="json") for provider in list_providers()]


def _list_apps(args: argparse.Namespace) -> JsonValue:
    provider_ids = (
        [args.provider]
        if args.provider is not None
        else [provider.id for provider in list_providers() if provider.available]
    )
    if not provider_ids:
        raise ProviderUnavailable(
            "no provider is installed. Run agws providers list to see registered providers"
        )
    return [
        app.model_dump(mode="json", exclude={"tools", "seed_schema"})
        for provider_id in provider_ids
        for app in get_provider(provider_id).list_apps()
    ]


def _inspect_app(args: argparse.Namespace) -> JsonValue:
    provider = get_provider(args.provider)
    for app in provider.list_apps():
        if app.app_id == args.app:
            details = app.model_dump(mode="json", exclude_none=True)
            details["provider_seed_schema"] = provider.seed_schema([app.app_id])
            return details
    raise ValueError(f"provider {provider.id!r} has no app {args.app!r}")


def _generate_world(args: argparse.Namespace) -> JsonValue:
    try:
        from .pipeline import generate_world
    except ModuleNotFoundError as error:
        if error.name not in {"httpx", "jinja2"}:
            raise
        raise ValueError(
            "Install generation support with uv run --extra generation"
        ) from error

    with console_progress(sys.stderr) as progress:
        path = asyncio.run(
            generate_world(
                config=args.config, output_dir=args.output, progress=progress
            )
        )
    return {"output": str(path)}


def _generate_bundle(args: argparse.Namespace) -> JsonValue:
    from .generation.run import generate

    with console_progress(sys.stderr) as progress:
        path = generate(
            config=args.config,
            output_dir=args.output,
            bundle_name=args.bundle_name,
            progress=progress,
        )
    return {"output": str(path)}


def _dashboard(args: argparse.Namespace) -> JsonValue:
    try:
        import uvicorn
        from .dashboard.app import create_app
    except ModuleNotFoundError as error:
        if error.name not in {"uvicorn", "jinja2", "starlette"}:
            raise
        raise ValueError(
            "Install dashboard support with uv run --extra dashboard"
        ) from error
    uvicorn.run(create_app(args.root), host="127.0.0.1", port=args.port)
    return None


def _generate_tasks(args: argparse.Namespace) -> JsonValue:
    from .generation.tasks import generate_tasks

    with console_progress(sys.stderr) as progress:
        path = asyncio.run(
            generate_tasks(
                world_path=args.world,
                config=args.config,
                output_dir=args.output,
                progress=progress,
            )
        )
    return {"output": str(path)}


def _validate_tasks(args: argparse.Namespace) -> JsonValue:
    from .generation.tasks import validate_tasks

    plans = validate_tasks(world_path=args.world, plans_path=args.plans)
    return {
        "status": "passed",
        "families": len(plans.families),
        "plans": sum(len(family.plans) for family in plans.families),
    }


def _generate_scenarios(args: argparse.Namespace) -> JsonValue:
    from .generation.state import generate_scenarios

    with console_progress(sys.stderr) as progress:
        path = asyncio.run(
            generate_scenarios(
                world_path=args.world,
                plans_path=args.plans,
                config=args.config,
                output_dir=args.output,
                bundle_name=args.bundle_name,
                progress=progress,
            )
        )
    return {"output": str(path)}


def _validate_bundle(args: argparse.Namespace) -> JsonValue:
    from .runtime.bundle import load_bundle
    from .verification import validate_replays

    bundle = load_bundle(args.bundle)
    for scenario_id in bundle.manifest.scenario_ids:
        report = validate_replays(bundle.world, bundle.scenario(scenario_id))
        if report.status != "passed":
            raise ValueError(f"Scenario {scenario_id!r} failed replay: {report.errors}")
    return {
        "status": "passed",
        "bundle_revision": bundle.manifest.bundle_revision,
        "replayed": len(bundle.manifest.scenario_ids),
    }


def _inspect_bundle(args: argparse.Namespace) -> JsonValue:
    from .runtime.bundle import load_bundle

    bundle = load_bundle(args.bundle)
    return bundle.manifest.model_dump(mode="json", exclude={"artifact_hashes"})


def _evaluate(args: argparse.Namespace) -> JsonValue:
    from .evaluation.config import EvaluationConfig
    from .evaluation.run import evaluate

    overrides = {
        k: v
        for k in ("backend", "model", "scenario_ids")
        if (v := getattr(args, k)) is not None
    }
    if args.bundle is not None:
        overrides["bundle"] = args.bundle.resolve()
    return evaluate(EvaluationConfig.load(args.config, overrides))


def _revalidate_scenarios(args: argparse.Namespace) -> JsonValue:
    from .runtime.revalidation import revalidate_scenarios

    path = revalidate_scenarios(
        bundle_path=args.bundle, config=args.config, output_dir=args.output
    )
    return {"output": str(path)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agws", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser(
        "evaluate", help="Score a published bundle with the selected backend"
    )
    evaluate.add_argument("--config", required=True, type=Path)
    evaluate.add_argument("--backend", choices=["verifiers-v1", "inspect-ai", "halo"])
    evaluate.add_argument("--model", help="Override the endpoint's served model ID")
    evaluate.add_argument(
        "--bundle",
        type=Path,
        help="Select a published bundle (defaults to the only bundle under output_dir/bundles)",
    )
    evaluate.add_argument(
        "--scenario-id",
        dest="scenario_ids",
        action="append",
        help="Select a scenario for this run (repeat to select several)",
    )
    evaluate.set_defaults(run=_evaluate)

    providers = commands.add_parser("providers", help="Discover registered providers")
    provider_commands = providers.add_subparsers(required=True)
    list_providers_command = provider_commands.add_parser(
        "list", help="Show provider availability"
    )
    list_providers_command.set_defaults(run=_list_providers)

    apps = commands.add_parser("apps", help="Discover apps and native tools")
    app_commands = apps.add_subparsers(required=True)
    list_apps = app_commands.add_parser("list", help="List available apps")
    list_apps.add_argument("--provider", help="Filter apps to one provider")
    list_apps.set_defaults(run=_list_apps)
    inspect_app = app_commands.add_parser(
        "inspect", help="Show app tools and seed schema"
    )
    inspect_app.add_argument("app", help="Provider app ID")
    inspect_app.add_argument("--provider", required=True, help="Provider ID")
    inspect_app.set_defaults(run=_inspect_app)

    generate = commands.add_parser(
        "generate-world",
        help="Generate a world and validate its tools in a runtime session",
    )
    generate.add_argument(
        "--config", "--world", required=True, type=Path, help="Workflow TOML"
    )
    generate.add_argument(
        "--output", type=Path, help="World destination (default: output_dir/world)"
    )
    generate.set_defaults(run=_generate_world)

    bundle = commands.add_parser(
        "generate",
        help="Generate a world and publish a scenario bundle",
    )
    bundle.add_argument(
        "--config",
        "--world",
        required=True,
        type=Path,
        help="Workflow TOML",
    )
    bundle.add_argument(
        "--output",
        type=Path,
        help="Override the workflow's output root",
    )
    bundle.add_argument(
        "--bundle-name",
        help="Directory name under output_dir/bundles (default: default)",
    )
    bundle.set_defaults(run=_generate_bundle)

    tasks = commands.add_parser(
        "generate-tasks", help="Generate task plans for a runtime-validated world"
    )
    tasks.add_argument(
        "--world", type=Path, help="World directory (default: output_dir/world)"
    )
    tasks.add_argument("--config", required=True, type=Path)
    tasks.add_argument(
        "--output",
        type=Path,
        help="Task plan destination (default: output_dir/task_plans)",
    )
    tasks.set_defaults(run=_generate_tasks)

    validate_plans = commands.add_parser(
        "validate-tasks", help="Validate saved plans against their world"
    )
    validate_plans.add_argument("--world", required=True, type=Path)
    validate_plans.add_argument("--plans", required=True, type=Path)
    validate_plans.set_defaults(run=_validate_tasks)

    scenarios = commands.add_parser(
        "generate-scenarios",
        help="Generate seeded scenarios and replay their verifiers",
    )
    scenarios.add_argument(
        "--world", type=Path, help="World directory (default: output_dir/world)"
    )
    scenarios.add_argument(
        "--plans",
        type=Path,
        help="Task plan directory (default: output_dir/task_plans)",
    )
    scenarios.add_argument("--config", required=True, type=Path)
    destination = scenarios.add_mutually_exclusive_group()
    destination.add_argument(
        "--bundle-name",
        help="Directory name under output_dir/bundles (default: default)",
    )
    destination.add_argument(
        "--output", type=Path, help="Publish to a specific directory"
    )
    scenarios.set_defaults(run=_generate_scenarios)

    revalidate = commands.add_parser(
        "revalidate-scenarios",
        help="Revalidate saved scenarios and publish a new bundle offline",
    )
    revalidate.add_argument(
        "--bundle", required=True, type=Path, help="Source evaluation bundle"
    )
    revalidate.add_argument(
        "--config",
        type=Path,
        help="Also validate the supplied workflow TOML",
    )
    revalidate.add_argument(
        "--output", required=True, type=Path, help="Fresh output directory"
    )
    revalidate.set_defaults(run=_revalidate_scenarios)

    validate = commands.add_parser(
        "validate", help="Check bundle integrity and replay every scenario offline"
    )
    validate.add_argument("--bundle", required=True, type=Path)
    validate.set_defaults(run=_validate_bundle)

    inspect = commands.add_parser(
        "inspect",
        help="Show the revisions, providers and scenario IDs of a saved bundle",
    )
    inspect.add_argument("--bundle", required=True, type=Path)
    inspect.set_defaults(run=_inspect_bundle)

    dashboard = commands.add_parser(
        "dashboard", help="Open the read-only world and evaluation workspace"
    )
    dashboard.add_argument(
        "--root",
        type=Path,
        default=Path("outputs"),
        help="Workspace containing worlds, task plans, bundles, and evaluation artifacts",
    )
    dashboard.add_argument(
        "--port", type=int, default=8501, help="Local dashboard port (default: 8501)"
    )
    dashboard.set_defaults(run=_dashboard)

    args = parser.parse_args(argv)
    try:
        output = args.run(args)
    except KeyboardInterrupt:
        parser.exit(130, "agws: interrupted\n")
    except ModuleNotFoundError as exc:
        if (
            args.command == "generate" or args.command.startswith("generate-")
        ) and exc.name in {"httpx", "jinja2", "rich"}:
            parser.exit(1, "agws: install the generation extra to generate artifacts\n")
        raise
    except (
        ProviderUnavailable,
        ProviderInfrastructureError,
        ValueError,
        OSError,
    ) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(output, indent=2))
