"""Deterministic comparison for exact-copy and standalone email answers."""

import re

from ..task_plans import EmailBodyMatch


_GREETING = re.compile(
    r"(?:hi|hello|hey|dear|greetings|good morning|good afternoon|good evening)"
    r"(?:,?\s+(.+?))?[,!.]?",
    re.IGNORECASE,
)
_CLOSINGS = {
    "thanks",
    "thank you",
    "many thanks",
    "best",
    "regards",
    "best regards",
    "kind regards",
    "warm regards",
    "best wishes",
    "sincerely",
    "cheers",
}
_NAME = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*\.?")


def _name(value: str) -> bool:
    words = value.split()
    return 1 <= len(words) <= 5 and all(
        _NAME.fullmatch(word) and not word[0].islower() for word in words
    )


def _greeting(line: str) -> bool:
    match = _GREETING.fullmatch(line.strip())
    if match is None:
        return False
    addressee = match[1]
    return (
        not addressee
        or addressee.casefold() in {"all", "everyone", "team", "there"}
        or _name(addressee)
    )


def _signoff(text: str) -> bool:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) == 1 and lines[0].startswith(("-", "—")):
        return _name(lines[0][1:].strip())
    return (
        len(lines) in (1, 2)
        and lines[0].rstrip(",.!").casefold() in _CLOSINGS
        and (len(lines) == 1 or _name(lines[1]))
    )


def email_body_matches(observed: object, expected: str, mode: EmailBodyMatch) -> bool:
    if not isinstance(observed, str):
        return False
    if mode == "exact":
        return observed == expected

    answer = expected.replace("\r\n", "\n").strip()
    body = observed.replace("\r\n", "\n").strip()
    first, newline, rest = body.partition("\n")
    candidates = [body]
    if newline and _greeting(first):
        candidates.append(rest.strip())
    for candidate in candidates:
        if candidate == answer:
            return True
        if candidate.startswith(answer):
            footer = candidate[len(answer) :].lstrip(" \t")
            if footer.startswith("\n") and _signoff(footer):
                return True
    return False
