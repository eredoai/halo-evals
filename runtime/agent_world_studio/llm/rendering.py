"""Render a user prompt and version both installed prompt resources."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files

from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

from ..models import JsonObject

_TEMPLATES = Environment(undefined=StrictUndefined, autoescape=False)


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    revision: str


def render_prompt(
    package: str,
    template_name: str,
    *,
    context: JsonObject,
    response_model: type[BaseModel],
) -> Prompt:
    resources = files(package).joinpath("prompts")
    system_source = resources.joinpath("system.md").read_bytes()
    template_source = resources.joinpath(template_name).read_bytes()
    template = _TEMPLATES.from_string(template_source.decode("utf-8"))

    return Prompt(
        system=system_source.decode("utf-8"),
        user=template.render(
            context=context, schema=response_model.model_json_schema()
        ),
        revision=sha256(system_source + b"\0" + template_source).hexdigest(),
    )
