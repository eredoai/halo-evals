"""Content hashes and atomic publication for generated artifacts."""

import json
from functools import cache
from hashlib import file_digest, sha256
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, JsonValue


def digest_json(value: JsonValue) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def artifact_revision(hashes: dict[str, str]) -> str:
    return digest_json(hashes)


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@cache
def runtime_revision() -> str:
    """Identify the installed Studio Python sources, including editable installs."""
    root = Path(__file__).parent
    return artifact_revision(
        {p.relative_to(root).as_posix(): hash_file(p) for p in root.rglob("*.py")}
    )


def bundle_files(root: Path) -> Iterator[Path]:
    """Include hidden files in integrity checks and reject symlinks at every level."""
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(
                f"Bundle assets must be local files: {path.relative_to(root)}"
            )
        if path.is_file():
            yield path


def write_text(path: Path, content: str) -> None:
    with NamedTemporaryFile(
        mode="w",
        dir=path.parent,
        prefix=".pending-",
        encoding="utf-8",
        newline="",
        delete_on_close=False,
    ) as stream:
        stream.write(content)
        stream.close()
        Path(stream.name).replace(path)


def write_json(path: Path, value: BaseModel | JsonValue) -> None:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    write_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def check_new_output(path: Path, inputs: list[Path]) -> Path:
    destination = Path(path).resolve()
    if any(destination.is_relative_to(Path(source).resolve()) for source in inputs):
        raise ValueError("Output must be outside its input artifacts")
    destination.mkdir(parents=True, exist_ok=False)
    return destination
