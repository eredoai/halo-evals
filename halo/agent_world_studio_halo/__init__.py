"""White Circle Halo evaluation of a Studio scenario."""

import asyncio
import json
import os
import select
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import (
    collect_results,
    write_trajectories_jsonl,
)
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry
from halo.inference.openai_client import build_openai_client


class StudioWorker:
    """One private pipe and one seeded Studio session per attempt."""

    def __init__(self, command: list[str], timeout: int) -> None:
        self.timeout = timeout
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def receive(self) -> dict:
        if not select.select([self.process.stdout], [], [], self.timeout)[0]:
            raise TimeoutError("Studio worker timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Studio worker closed before sending its result")
        return json.loads(line)

    def request(self, **message) -> dict:
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        return self.receive()

    def close(self) -> None:
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()


class StudioEnvironment(NativeToolUseEnvironment):
    def __init__(
        self, task: dict, worker_command: list[str], max_turns: int, timeout: int
    ) -> None:
        self.task = task
        self.worker_command = worker_command
        self.timeout = timeout
        self.workers: dict[int, StudioWorker] = {}
        registry = NativeToolRegistry()
        for spec in task["tools"]:
            registry.register(
                NativeTool(
                    name=spec["id"],
                    description=spec["description"],
                    input_schema=spec["parameters"],
                    handler=partial(self.call, spec["id"]),
                )
            )
        super().__init__(
            registry, max_turns=max_turns, tool_success_reward=0, tool_error_penalty=0
        )

    def _reset_single(
        self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None
    ) -> Trajectory:
        if prompt != self.task["instruction"]:
            raise ValueError("Halo prompt differs from the published scenario")
        trajectory = super()._reset_single(prompt, context)
        worker = StudioWorker(self.worker_command, self.timeout)
        self.workers[id(trajectory)] = worker
        if worker.receive() != {"ready": self.task["id"]}:
            raise ValueError("Unexpected Studio worker identity")
        return trajectory

    def call(self, tool_id: str, /, **arguments) -> str:
        worker = self.workers[id(self.active_trajectory())]
        result = worker.request(method="call", tool=tool_id, arguments=arguments)
        if not result["success"]:
            raise ValueError(json.dumps(result["error"]))
        return json.dumps(result["payload"], ensure_ascii=False)

    def _grade_episode(
        self, trajectory: Trajectory, context: dict[str, Any] | None = None
    ) -> EpisodeGrade:
        last = trajectory.messages[-1]
        final_answer = (
            last.content if last.role == "assistant" and not last.tool_calls else ""
        )
        result = self.workers[id(trajectory)].request(
            method="grade", final_answer=final_answer
        )
        score = result.pop("score")
        trajectory.info["studio"] = result
        return EpisodeGrade(objective=float(score))

    def _release_episode(self, episode_id: int) -> None:
        self.workers.pop(id(self._episode(episode_id))).close()

    def close(self) -> None:
        for worker in self.workers.values():
            worker.close()
        self.workers.clear()
        super().close()


async def evaluate(request: dict) -> None:
    config = request["config"]
    directory = Path(request["directory"])
    rollout = RolloutConfig(
        model_name=config["model"], request_timeout=config["timeout_seconds"]
    )
    results = {}
    limit = asyncio.Semaphore(config.get("max_concurrency") or 1)
    async with build_openai_client(
        config["base_url"], os.environ.get(config["api_key_env"]) or "EMPTY"
    ) as client:

        async def run_task(task: dict) -> None:
            command = [
                request["studio_python"],
                "-m",
                "agent_world_studio.evaluation.worker",
                config["bundle"],
                request["bundle_revision"],
                task["id"],
            ]
            if config.get("judge") is not None:
                command.extend(["--judge-settings", json.dumps(config["judge"])])
            env = StudioEnvironment(
                task, command, config["max_turns"], config["timeout_seconds"]
            )
            try:
                async with asyncio.timeout(config["timeout_seconds"]):
                    (row,) = await collect_results(
                        env,
                        [
                            {
                                "id": task["id"],
                                "prompt": task["instruction"],
                                "context": {},
                            }
                        ],
                        client,
                        rollout=rollout,
                        max_workers=1,
                        collect_trajectories=True,
                    )
                results[task["id"]] = row
                write_trajectories_jsonl(
                    str(directory / "halo.jsonl"),
                    {"model": config["model"]},
                    [results[t["id"]] for t in request["tasks"] if t["id"] in results],
                )
                (sample,) = row["samples"]
                if error := sample.get("error") or sample.get("generation_error"):
                    raise RuntimeError(f"Halo episode {task['id']} failed: {error}")
            finally:
                env.close()

        async def run_with_limit(task: dict) -> None:
            async with limit:
                await run_task(task)

        async with asyncio.TaskGroup() as jobs:
            for task in request["tasks"]:
                jobs.create_task(run_with_limit(task))


def main() -> None:
    asyncio.run(evaluate(json.load(sys.stdin)))
