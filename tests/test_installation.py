"""Check that the installation guidance matches the locked dependencies."""

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_apple_silicon_gpu_requirements_match_locked_pytorch() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    torch = next(package for package in lock["package"] if package["name"] == "torch")

    targets = set()
    for wheel in torch["wheels"]:
        match = re.search(r"-macosx_(\d+)_(\d+)_arm64\.whl$", wheel["url"])
        if match:
            major, minor = match.groups()
            targets.add(major if minor == "0" else f"{major}.{minor}")

    # A single documented minimum must apply to every Apple Silicon wheel.
    assert len(targets) == 1, targets
    minimum = targets.pop()
    for path in ("docs/getting-started.md", "CHANGELOG.md"):
        text = (REPO_ROOT / path).read_text(encoding="utf-8")
        requirements = [
            line
            for line in text.splitlines()
            if "Apple Silicon" in line and "`gpu`" in line and "`all`" in line
        ]
        assert requirements, f"Missing Apple Silicon requirements in {path}"
        assert f"macOS {minimum} " in requirements[0], path
