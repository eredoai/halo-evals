import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from pydantic import AnyHttpUrl

from ..artifacts import runtime_revision, write_json
from ..models import require_secure_model_endpoint
from ..runtime.bundle import EvaluationBundle, load_bundle
from .config import EvaluationConfig
from .results import SavedConfig, SavedScores, ScoredEpisode


def _prime(config: SavedConfig, directory: Path, env: dict[str, str]) -> list[dict]:
    executable = Path(sys.executable).with_name("vf-run")
    if not executable.is_file():
        raise ValueError(
            "Install the agent-world-studio-taskset workspace package for verifiers-v1"
        )
    args = [
        str(executable),
        "agent-world-studio-taskset",
        "--env.taskset.world_path",
        str(config.bundle),
        "--select.include.ids",
        json.dumps(config.scenario_ids),
        "--env.agent.harness.id",
        config.harness,
        "--env.agent.runtime.type",
        "subprocess",
        "--env.agent.max_turns",
        str(config.max_turns),
        "--env.timeout.episode",
        str(config.timeout_seconds),
        "-m",
        config.model,
        "--client.type",
        "eval",
        "--client.base_url",
        config.base_url,
        "--client.api_key_var",
        config.api_key_env,
        "-r",
        "1",
        "-o",
        str(directory),
        "--run.dir",
        "prime",
    ]
    if config.max_concurrency is not None:
        args.extend(["-c", str(config.max_concurrency)])
    if config.judge is not None:
        args.extend(["--env.taskset.judge_settings", config.judge.model_dump_json()])
    subprocess.run(args, check=True, stdout=sys.stderr, env=env)
    episodes = []
    for line in (directory / "prime/traces.jsonl").read_text().splitlines():
        record = json.loads(line)
        if not record["ok"] or record["is_timeout"]:
            raise ValueError(f"Prime episode failed for {record['task']['data']['id']}")
        (trace,) = record["traces"]
        if not trace["ok"] or trace["is_timeout"]:
            raise ValueError(f"Prime rollout failed for {record['task']['data']['id']}")
        episodes.append(
            trace["info"]["studio"] | {"score": trace["rewards"]["studio"]["score"]}
        )
    return episodes


def _halo(
    config: SavedConfig, directory: Path, bundle: EvaluationBundle, env: dict[str, str]
) -> list[dict]:
    executable = config.halo_executable or shutil.which("agws-halo")
    if not executable or not Path(executable).is_file():
        raise ValueError(
            "Sync the Halo evaluation project and set halo_executable to its agws-halo executable"
        )
    manifest = bundle.manifest
    catalog = {tool.id: tool for tool in bundle.world.catalog.tools}
    tasks = []
    for scenario_id in config.scenario_ids:
        task = bundle.scenario(scenario_id).task
        tasks.append(
            {
                "id": scenario_id,
                "instruction": task.instruction,
                "tools": [
                    catalog[name].model_dump(
                        include={"id", "description", "parameters"}
                    )
                    for name in task.allowed_tool_ids
                ],
            }
        )
    request = {
        "config": config.model_dump(mode="json", by_alias=True),
        "studio_python": sys.executable,
        "bundle_revision": manifest.bundle_revision,
        "directory": str(directory),
        "tasks": tasks,
    }
    subprocess.run(
        [str(executable)],
        input=json.dumps(request),
        text=True,
        check=True,
        stdout=sys.stderr,
        env=env,
    )
    episodes = []
    for line in (directory / "halo.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["type"] == "episode":
            episodes.append(record["info"]["studio"] | {"score": record["reward"]})
    return episodes


def _run(
    config: SavedConfig, directory: Path, bundle: EvaluationBundle, env: dict[str, str]
) -> SavedScores:
    if config.backend == "verifiers-v1":
        episodes = _prime(config, directory, env)
    elif config.backend == "inspect-ai":
        try:
            from .inspect_backend import run_inspect
        except ModuleNotFoundError as error:
            if error.name != "inspect_ai":
                raise
            raise ValueError(
                "Install the Studio inspect extra for inspect-ai"
            ) from error

        episodes = run_inspect(
            config, directory, bundle, api_key=env.get(config.api_key_env) or "EMPTY"
        )
    else:
        episodes = _halo(config, directory, bundle, env)
    scored = [ScoredEpisode.model_validate(episode) for episode in episodes]
    if sorted(e.scenario_id for e in scored) != sorted(config.scenario_ids):
        raise ValueError("Runner results differ from the selected scenarios")
    revision = bundle.manifest.bundle_revision
    for episode in scored:
        if episode.bundle_revision != revision:
            raise ValueError("Runner scored a different bundle revision")
        if episode.runtime_revision != config.runtime_revision:
            raise ValueError("Runner scored with a different Studio runtime revision")
        verifier = bundle.scenario(episode.scenario_id).verifier
        if episode.assertions.keys() != set(verifier.assertion_ids):
            raise ValueError(
                f"Runner assertion IDs differ from scenario {episode.scenario_id!r}"
            )
    by_id = {episode.scenario_id: episode for episode in scored}
    return SavedScores(
        backend=config.backend,
        harness=config.harness,
        model=config.model,
        bundle_revision=revision,
        directory=str(directory),
        episodes=[by_id[scenario_id] for scenario_id in config.scenario_ids],
    )


def evaluate(config: EvaluationConfig) -> dict:
    env = os.environ.copy()
    endpoint = AnyHttpUrl(config.base_url)
    if env.get(config.api_key_env):
        require_secure_model_endpoint(endpoint)
    elif endpoint.scheme == "http":
        # Pin keyless HTTP runs before any runner can load a fallback credential.
        env[config.api_key_env] = "EMPTY"
    bundle = load_bundle(config.bundle)
    manifest = bundle.manifest
    scenario_ids = config.scenario_ids or manifest.scenario_ids
    known_ids = set(manifest.scenario_ids)
    for scenario_id in scenario_ids:
        if scenario_id not in known_ids:
            raise ValueError(f"Unknown scenario {scenario_id!r}")
    if config.output_dir.resolve().is_relative_to(config.bundle.resolve()):
        raise ValueError("Evaluation output must be outside the published bundle")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{config.backend}-", dir=config.output_dir))
    saved = SavedConfig(
        **config.model_dump(exclude={"scenario_ids"}),
        scenario_ids=scenario_ids,
        bundle_revision=manifest.bundle_revision,
        runtime_revision=runtime_revision(),
    )
    write_json(directory / "config.json", saved.model_dump(mode="json", by_alias=True))
    print(f"Evaluation artifacts: {directory}", file=sys.stderr)
    try:
        summary = _run(saved, directory, bundle, env)
        write_json(directory / "results.json", summary)
    except subprocess.CalledProcessError as error:
        write_json(
            directory / "failure.json",
            {"backend": config.backend, "exit_code": error.returncode},
        )
        raise ValueError(
            f"{config.backend} exited with code {error.returncode}. See {directory}"
        ) from error
    except Exception as error:
        write_json(
            directory / "failure.json",
            {"backend": config.backend, "error": type(error).__name__},
        )
        raise
    return summary.model_dump(mode="json")
