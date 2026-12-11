import json
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from typing import Any

from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState, generate, use_tools
from inspect_ai.tool import Tool, ToolDef, ToolError, ToolParams
from pydantic import model_serializer

from ..app_providers.contracts import ToolFailure
from ..models import JsonObject, ToolSpec
from ..runtime.bundle import EvaluationBundle
from ..runtime.episode import StudioEpisode, open_episode
from .config import EvaluationConfig
from .results import SavedConfig


class PublishedParameters(ToolParams):
    published: JsonObject

    @model_serializer
    def wire_schema(self) -> JsonObject:
        # Inspect requires parameter descriptions internally. Send the approved schema verbatim.
        return self.published


def _tool(episode: StudioEpisode, spec: ToolSpec) -> Tool:
    # Inspect uses this exact **kwargs: Any signature for dynamic tool schemas.
    async def call(**kwargs: Any) -> str:
        result = episode.session.execute(spec.id, kwargs)
        if isinstance(result, ToolFailure):
            raise ToolError(result.error.model_dump_json())
        return json.dumps(result.payload, ensure_ascii=False)

    parameters = PublishedParameters(published=spec.parameters, **spec.parameters)
    for name, parameter in parameters.properties.items():
        parameter.description = parameter.description or name
    return ToolDef(
        call, name=spec.id, description=spec.description, parameters=parameters
    ).as_tool()


def _task(episode: StudioEpisode, config: EvaluationConfig) -> Task:
    judge = None
    if config.judge is not None:
        from ..verification.judge import model_judge

        judge = model_judge(config.judge)

    @scorer(metrics=[mean()], name="studio")
    def studio_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            output = state.output
            final_answer = (
                output.completion
                if not output.empty and not output.message.tool_calls
                else ""
            )
            result = episode.grade(final_answer, judge=judge)
            return Score(value=result.score, metadata=episode.diagnostics(result))

        return score

    scenario = episode.scenario
    tools = [_tool(episode, spec) for spec in episode.session.tools()]
    return Task(
        name=scenario.scenario.id,
        dataset=[Sample(id=scenario.scenario.id, input=scenario.task.instruction)],
        solver=[use_tools(*tools), generate()],
        scorer=studio_scorer(),
        turn_limit=config.max_turns,
        time_limit=config.timeout_seconds,
    )


def run_inspect(
    config: SavedConfig, directory: Path, bundle: EvaluationBundle, *, api_key: str
) -> list[dict]:
    model = get_model(
        f"openai-api/studio/{config.model}",
        base_url=config.base_url,
        api_key=api_key,
        responses_api=False,
        strict_tools=False,
    )
    episodes = []
    limit = config.max_concurrency or 1
    for batch in batched(config.scenario_ids, limit):
        with ExitStack() as sessions:
            tasks = [
                _task(sessions.enter_context(open_episode(bundle, key)), config)
                for key in batch
            ]
            logs = inspect_eval(
                tasks,
                model=model,
                max_tasks=limit,
                log_dir=str(directory),
                display="none",
                retry_on_error=0,
                score_on_error=False,
            )
        for log in logs:
            scenario_id = log.eval.task
            if log.status != "success" or not log.samples:
                reason = log.error.message if log.error else log.status
                raise ValueError(f"Inspect failed for {scenario_id}: {reason}")
            (sample,) = log.samples
            if sample.error or sample.scores is None:
                raise ValueError(f"Inspect failed for {scenario_id}: {sample.error}")
            if sample.limit and sample.limit.type in {"time", "working"}:
                raise ValueError(f"Inspect timed out for {scenario_id}")
            score = sample.scores["studio"]
            episodes.append(score.metadata | {"score": score.value})
    return episodes
