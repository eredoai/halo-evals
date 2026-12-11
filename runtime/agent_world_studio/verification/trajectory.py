"""Resolve a later reference action's arguments from actual earlier tool results."""

import json

from pydantic import JsonValue

from ..models import JsonObject


def resolve_arguments(arguments: JsonObject, results: list[JsonValue]) -> JsonObject:
    def resolve(value: JsonValue) -> JsonValue:
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "$concat" in value:
            parts = value["$concat"]
            if set(value) != {"$concat"} or not isinstance(parts, list) or not parts:
                raise ValueError(
                    "A $concat binding takes a nonempty list of text and result values"
                )
            text = []
            for part in parts:
                item = resolve(part)
                if not isinstance(item, (str, int, float)) or isinstance(item, bool):
                    raise ValueError("A $concat part must resolve to text or a number")
                text.append(
                    item if isinstance(item, str) else json.dumps(item, allow_nan=False)
                )
            return "".join(text)
        if "$result" not in value:
            return {key: resolve(item) for key, item in value.items()}
        path = value["$result"]
        if set(value) != {"$result"} or not isinstance(path, list) or not path:
            raise ValueError(
                "A $result binding takes one path beginning with an earlier call index"
            )
        step, *fields = path
        if type(step) is not int or not 0 <= step < len(results):
            raise ValueError(f"No earlier result for call index {step!r}")
        result = results[step]
        for index, key in enumerate(fields, start=1):
            if isinstance(result, dict) and isinstance(key, str) and key in result:
                result = result[key]
            elif (
                isinstance(result, list) and type(key) is int and 0 <= key < len(result)
            ):
                result = result[key]
            else:
                if isinstance(result, dict):
                    shape = f"available keys are {list(result)[:25]}"
                elif isinstance(result, list):
                    shape = f"the list has {len(result)} entries"
                else:
                    shape = f"the value has type {type(result).__name__}"
                raise ValueError(
                    f"No value at result path {path!r}: at {path[:index]!r}, {shape}"
                )
        return result

    return {key: resolve(value) for key, value in arguments.items()}
