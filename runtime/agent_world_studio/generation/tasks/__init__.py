"""Task planning and offline validation of saved plans."""

from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from ..progress import StageProgress
from .validation import validate_tasks

if TYPE_CHECKING:
    from ...llm.client import StructuredGenerator


async def generate_tasks(
    *,
    world_path: str | Path | None = None,
    config: str | Path,
    output_dir: str | Path | None = None,
    generator: "StructuredGenerator | None" = None,
    progress: StageProgress = nullcontext,
) -> Path:
    from .generate import generate_tasks as run

    return await run(
        world_path=world_path,
        config=config,
        output_dir=output_dir,
        generator=generator,
        progress=progress,
    )


__all__ = ["generate_tasks", "validate_tasks"]
