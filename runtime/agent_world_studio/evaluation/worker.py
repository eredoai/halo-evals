"""Private stdio control channel for local evaluation adapters."""

import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING

from ..models import ModelSettings
from ..runtime.bundle import load_bundle
from ..runtime.episode import StudioEpisode, open_episode

if TYPE_CHECKING:
    from ..verification.judge import RubricJudge


def _reply(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False), flush=True)


def _handle(episode: StudioEpisode, request: dict, judge: "RubricJudge | None") -> dict:
    match request["method"]:
        case "call":
            result = episode.session.execute(request["tool"], request["arguments"])
            return result.model_dump(mode="json")
        case "grade":
            grade = episode.grade(request.get("final_answer", ""), judge=judge)
            return episode.diagnostics(grade) | {"score": grade.score}
        case "reset":
            episode.reset()
            return {"reset": True}
        case _:
            raise ValueError("Unknown worker method")


async def _serve(
    episode: StudioEpisode, *, mcp: bool, judge: "RubricJudge | None"
) -> None:
    async with AsyncExitStack() as stack:
        ready = {"ready": episode.scenario.scenario.id}
        if mcp:
            from ..runtime.http_tools import serve_tools

            ready["prompt"] = episode.scenario.task.instruction
            ready["url"] = await stack.enter_async_context(
                serve_tools(episode.session, ready["prompt"])
            )
        _reply(ready)
        while line := await asyncio.to_thread(sys.stdin.readline):
            _reply(_handle(episode, json.loads(line), judge))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("revision", nargs="?")
    parser.add_argument("scenario", nargs="?")
    parser.add_argument(
        "--judge-settings", help="Trusted rubric model settings as JSON"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--mcp", action="store_true")
    args = parser.parse_args()
    if args.list:
        if args.revision or args.scenario:
            parser.error("Task listing takes only a bundle path")
        bundle = load_bundle(args.bundle)
        _reply(
            [
                {
                    "id": key,
                    "prompt": bundle.scenario(key).task.instruction,
                    "bundle_revision": bundle.manifest.bundle_revision,
                }
                for key in bundle.manifest.scenario_ids
            ]
        )
        return
    if not args.revision or not args.scenario:
        parser.error("Opening an episode requires its bundle revision and scenario ID")
    bundle = load_bundle(
        args.bundle, scenario_id=args.scenario, expected_revision=args.revision
    )
    judge = None
    if args.judge_settings is not None:
        from ..verification.judge import model_judge

        judge = model_judge(ModelSettings.model_validate_json(args.judge_settings))
    with open_episode(bundle, args.scenario) as episode:
        asyncio.run(_serve(episode, mcp=args.mcp, judge=judge))


if __name__ == "__main__":
    main()
