"""Generate, inspect and run executable business worlds."""

from typing import TYPE_CHECKING

from .generation.tasks import generate_tasks, validate_tasks
from .runtime.bundle import load_bundle
from .runtime.world import load_world
from .verification import verify

if TYPE_CHECKING:
    from .generation.run import generate
    from .generation.state import generate_scenarios
    from .pipeline import generate_world
    from .runtime.revalidation import revalidate_scenarios


def __getattr__(name: str):
    # Runtime-only imports must work without HTTP or template dependencies.
    if name == "generate":
        from .generation.run import generate

        return generate
    if name == "generate_scenarios":
        from .generation.state import generate_scenarios

        return generate_scenarios
    if name == "generate_world":
        from .pipeline import generate_world

        return generate_world
    if name == "revalidate_scenarios":
        from .runtime.revalidation import revalidate_scenarios

        return revalidate_scenarios
    raise AttributeError(name)


__all__ = [
    "generate",
    "generate_world",
    "generate_tasks",
    "generate_scenarios",
    "revalidate_scenarios",
    "validate_tasks",
    "load_world",
    "load_bundle",
    "verify",
]
