from pathlib import Path
from typing import Literal

from pydantic import Field

from ..config import (
    Backend,
    EvaluationSettings,
    GenerationSettings,
    parse_workflow_config,
)
from ..config import ScenarioIds as ScenarioIds
from ..models import ContractModel, NonBlankText


class Harnesses(ContractModel):
    prime: Literal["null"] = Field(default="null", alias="verifiers-v1")
    inspect_ai: Literal["generate"] = Field(default="generate", alias="inspect-ai")
    halo: Literal["native-tool-use"] = "native-tool-use"


class EvaluationConfig(EvaluationSettings):
    backend: Backend
    bundle: Path
    model: NonBlankText
    base_url: NonBlankText
    output_dir: Path

    @property
    def harness(self) -> str:
        return Harnesses().model_dump(by_alias=True)[self.backend]

    @classmethod
    def load(cls, path: Path, overrides: dict) -> "EvaluationConfig":
        workflow = parse_workflow_config(path.read_bytes())
        if workflow.evaluation is None:
            raise ValueError("Evaluating requires an [evaluation] table")
        layout = workflow.layout(path)
        settings = workflow.evaluation.model_dump(exclude_unset=True) | overrides
        if settings.get("judge") is None and "generation" in workflow.world_settings:
            generation = GenerationSettings.model_validate(
                workflow.world_settings["generation"]
            )
            settings["judge"] = generation.models.verifiers or generation.models.default
        settings["output_dir"] = layout.root / "eval"
        if "bundle" not in settings:
            published = sorted(
                p.parent for p in layout.bundles.glob("*/manifest.json") if p.is_file()
            )
            if len(published) > 1:
                raise ValueError(
                    f"Multiple bundles in {layout.bundles}. Select one with --bundle PATH"
                )
            if not published:
                raise ValueError(
                    f"No published bundle in {layout.bundles}. Generate a bundle or pass --bundle PATH"
                )
            settings["bundle"] = published[0]
        config = cls.model_validate(settings)
        if config.halo_executable is not None:
            config.halo_executable = (path.parent / config.halo_executable).absolute()
        return config
