"""Generate validated model output from an OpenAI-compatible endpoint."""

import asyncio
import os
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from ..models import ModelSettings, require_secure_model_endpoint

ResponseT = TypeVar("ResponseT", bound=BaseModel)
_MAX_REPAIRS = 2
_TRANSIENT_STATUS = {429, 502, 503, 504}
_PUBLIC_ERROR_CODES = {
    "authentication_error",
    "context_length_exceeded",
    "insufficient_quota",
    "invalid_api_key",
    "invalid_request_error",
    "model_not_found",
    "permission_denied",
    "rate_limit_exceeded",
    "server_error",
    "unsupported_parameter",
}


class GenerationError(ValueError):
    """A model request could not produce a valid structured response."""


class InvalidModelResponse(GenerationError):
    """The endpoint returned content that failed validation after bounded repair."""


def _status_detail(response: httpx.Response) -> str:
    # Free-form upstream messages can echo prompts or credentials into saved reports.
    try:
        payload = response.json()
    except ValueError:
        payload = None
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        for field in ("code", "type"):
            code = error.get(field)
            if isinstance(code, str) and code in _PUBLIC_ERROR_CODES:
                return code
    return httpx.codes.get_reason_phrase(response.status_code)


class StructuredGenerator(Protocol):
    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ResponseT],
        settings: ModelSettings,
        validation_context: object | None = None,
    ) -> ResponseT: ...


class OpenAICompatibleGenerator:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ResponseT],
        settings: ModelSettings,
        validation_context: object | None = None,
    ) -> ResponseT:
        api_key = os.environ.get(settings.api_key_env)
        if not api_key or not api_key.strip():
            raise GenerationError(
                f"Set {settings.api_key_env} before requesting model generation"
            )
        require_secure_model_endpoint(settings.base_url)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        repairs_remaining = _MAX_REPAIRS
        while True:
            content = await self._complete(settings, api_key, messages)
            try:
                return response_model.model_validate_json(
                    content, context=validation_context
                )
            except ValidationError as error:
                issues = error.errors(
                    include_input=False, include_context=False, include_url=False
                )
                repair_details = "\n".join(
                    f"{'.'.join(map(str, item['loc'])) or 'response'}: {item['msg']}"
                    for item in issues
                )
                if repairs_remaining == 0:
                    raise InvalidModelResponse(
                        f"Model {settings.model!r} returned invalid {response_model.__name__} "
                        f"after {_MAX_REPAIRS + 1} attempts.\n{repair_details}"
                    ) from None

                messages.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": "Return a corrected JSON object. Fix these validation errors:\n"
                            + repair_details,
                        },
                    ]
                )
                repairs_remaining -= 1

    async def _complete(
        self, settings: ModelSettings, api_key: str, messages: list[dict[str, str]]
    ) -> str:
        endpoint = f"{str(settings.base_url).rstrip('/')}/chat/completions"
        try:
            for attempt in range(3):
                response = await self._client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": settings.model,
                        "temperature": settings.temperature,
                        "response_format": {"type": "json_object"},
                        "messages": messages,
                    },
                    timeout=settings.timeout_seconds,
                    follow_redirects=False,
                )
                if response.status_code not in _TRANSIENT_STATUS or attempt == 2:
                    break
                retry_after = response.headers.get("Retry-After", "")
                if (
                    retry_after.isascii()
                    and retry_after.isdecimal()
                    and len(retry_after) <= 6
                ):
                    delay = int(retry_after)
                    if delay > settings.timeout_seconds:
                        break
                else:
                    delay = 2**attempt
                await asyncio.sleep(delay)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise GenerationError(
                f"Model endpoint returned HTTP {error.response.status_code} ({_status_detail(error.response)})"
            ) from None
        except httpx.RequestError as error:
            raise GenerationError(
                f"Could not reach model endpoint ({type(error).__name__})"
            ) from None

        try:
            message = response.json()["choices"][0]["message"]
        except (ValueError, TypeError, KeyError, IndexError):
            raise GenerationError(
                "Model endpoint returned an invalid chat completion"
            ) from None
        if isinstance(message, dict):
            if message.get("refusal"):
                raise GenerationError("Model refused the generation request")
            if isinstance(content := message.get("content"), str):
                return content
        raise GenerationError("Model endpoint returned no text content")
