"""Loopback Chat Completions fixture for the two Studio scoring controls."""

import argparse
import json
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web
from verifiers.v1.dialects.chat import ChatDialect

from agent_world_studio.runtime.bundle import load_bundle
from agent_world_studio.scenarios import ToolCall
from agent_world_studio.verification.trajectory import resolve_arguments


def scripted_model(
    cases: dict[str, list[ToolCall]],
    final_answers: dict[str, str] | None = None,
) -> web.Application:
    dialect = ChatDialect()

    async def complete(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        model = body["model"]
        if model not in {"scripted", "no-op"}:
            raise web.HTTPBadRequest(text="Select scripted or no-op")
        instruction = next(
            msg["content"] for msg in body["messages"] if msg["role"] == "user"
        )
        if instruction not in cases:
            raise web.HTTPBadRequest(text="Prompt does not match a configured scenario")
        actions = cases[instruction]
        turn = sum(msg["role"] == "assistant" for msg in body["messages"])
        final_answer = (
            (final_answers or {}).get(instruction, "Done")
            if model == "scripted"
            else "Done"
        )
        message = {"role": "assistant", "content": final_answer}
        reason = "stop"
        if model == "scripted" and turn < len(actions):
            action = actions[turn]
            results = [
                json.loads(msg["content"])
                for msg in body["messages"]
                if msg["role"] == "tool"
            ]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{turn}",
                        "type": "function",
                        "function": {
                            "name": action.tool_id,
                            "arguments": json.dumps(
                                resolve_arguments(action.arguments, results)
                            ),
                        },
                    }
                ],
            }
            reason = "tool_calls"
        response = {
            "id": f"chatcmpl-{turn}",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        if dialect.streaming(body):
            return web.Response(
                body=b"".join(dialect.stream_events(response)),
                content_type="text/event-stream",
            )
        return web.json_response(response)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Studio workflow or native Prime TOML"
    )
    parser.add_argument(
        "--bundle", type=Path, help="Serve an existing published bundle"
    )
    args = parser.parse_args()
    with args.config.open("rb") as source:
        config = tomllib.load(source)
    if "evaluation" in config:
        from agent_world_studio.evaluation.config import EvaluationConfig

        overrides = {"bundle": args.bundle.resolve()} if args.bundle else {}
        pilot = EvaluationConfig.load(args.config, overrides)
        endpoint = urlsplit(pilot.base_url)
        bundle = load_bundle(pilot.bundle)
        ids = pilot.scenario_ids or bundle.manifest.scenario_ids
    elif "orchestrator" in config:
        (source,) = config["orchestrator"]["train"]["source"]
        endpoint = urlsplit(config["orchestrator"]["model"]["client"]["base_url"])
        bundle = load_bundle(args.bundle or source["env"]["taskset"]["world_path"])
        ids = source["select"]["include"]["ids"]
    else:
        endpoint = urlsplit(config["client"]["base_url"])
        bundle = load_bundle(args.bundle or config["env"]["taskset"]["world_path"])
        ids = config["select"]["include"]["ids"]
    if endpoint.hostname != "127.0.0.1" or endpoint.port is None:
        parser.error(
            "The scripted fixture requires a loopback base_url with an explicit port"
        )
    cases = {}
    final_answers = {}
    for scenario_id in ids:
        scenario = bundle.scenario(scenario_id)
        if scenario.task.instruction in cases:
            parser.error("Scripted controls require distinguishable public prompts")
        cases[scenario.task.instruction] = scenario.reference_solution.actions
        if scenario.reference_solution.final_answer:
            final_answers[scenario.task.instruction] = (
                scenario.reference_solution.final_answer
            )
    web.run_app(
        scripted_model(cases, final_answers),
        host="127.0.0.1",
        port=endpoint.port,
    )
