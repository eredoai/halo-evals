"""Identify supported simulator distributions installed from Git or wheels."""

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from pathlib import Path

from ..artifacts import artifact_revision, hash_file


class ProviderUnavailable(RuntimeError):
    """The required simulator distribution is missing or incompatible."""


@dataclass(frozen=True)
class SimulatorPin:
    package: str
    module: str
    revision: str
    wheel_digest: str

    def verify(self) -> None:
        try:
            installed = distribution(self.package)
        except PackageNotFoundError as error:
            raise ProviderUnavailable(f"Missing distribution {self.package}") from error
        source = installed.read_text("direct_url.json")
        try:
            origin = json.loads(source) if source is not None else {}
        except json.JSONDecodeError as error:
            raise ProviderUnavailable(
                f"Invalid {self.package} direct_url.json"
            ) from error
        if not isinstance(origin, dict) or not isinstance(
            origin.get("vcs_info", {}), dict
        ):
            raise ProviderUnavailable(f"Invalid {self.package} direct_url.json")
        if "vcs_info" in origin:
            commit = origin["vcs_info"].get("commit_id")
            if commit == self.revision:
                return
            detail = f"installed Git revision {commit!r}"
        elif installed.read_text("WHEEL") and self._wheel_matches(installed):
            return
        else:
            detail = "installed files differ from the pinned wheel"
        raise ProviderUnavailable(
            f"{self.package} requires revision {self.revision} ({detail}). "
            "Install the pinned provider extra or its matching wheel."
        )

    def _wheel_matches(self, installed: Distribution) -> bool:
        root = Path(installed.locate_file(self.module))
        hashes = {}
        for folder, dirs, files in root.walk():
            if "__pycache__" in dirs:
                dirs.remove("__pycache__")
            for name in files:
                path = folder / name
                if not path.is_file():
                    return False
                key = f"{self.module}/{path.relative_to(root).as_posix()}"
                hashes[key] = hash_file(path)
        for name in ("METADATA", "entry_points.txt"):
            value = installed.read_text(name)
            if value is None:
                return False
            hashes[name] = sha256(value.encode()).hexdigest()
        return artifact_revision(hashes) == self.wheel_digest


AUTOMATIONBENCH = SimulatorPin(
    "automation-bench",
    "automationbench",
    "4a8e1061254004d9dac807054eed33fad7d1ff14",
    "f2d95b6717cda41716e407b26f2d1886e5d23652070dda65dacf46438dd2c20f",
)
ENV0_REVISION = "a292cc5aae29b12a0779da895616175485a526af"
MOCK_GMAIL = SimulatorPin(
    "mock-gmail",
    "mock_gmail",
    ENV0_REVISION,
    "9ea04085aed21308d6e3022f4bf8c78a5fa74b96ff5f89141c3be96a4851b3be",
)
MOCK_SLACK = SimulatorPin(
    "mock-slack",
    "mock_slack",
    ENV0_REVISION,
    "1bd8a637d7edfb4c930ddabe1cb60a67d945e7fd526fc19b57f172c91faabb49",
)
