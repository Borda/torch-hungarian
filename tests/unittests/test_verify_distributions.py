"""Tests for the check of built distributions against the release tag."""

import importlib.util
import subprocess
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "verify_distributions.py"
WHEEL = "torch_hungarian-0.3.0-py3-none-any.whl"
SDIST = "torch_hungarian-0.3.0.tar.gz"


@pytest.fixture(scope="module")
def verifier() -> ModuleType:
    """Load the release script by path; it is not an importable package module."""
    spec = importlib.util.spec_from_file_location("verify_distributions", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def release(verifier: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run the check on named distributions, faking pip and what each install leaves behind."""

    def run(names: list[str], versions: list[str], origin: Path | None = None) -> int:
        (tmp_path / "dist").mkdir()
        for name in names:
            (tmp_path / "dist" / name).write_bytes(b"")
        installed = ModuleSpec("torch_linear_assignment", None, origin=str(origin or "/site-packages/x/__init__.py"))
        answers = iter(versions)
        monkeypatch.setattr(verifier.subprocess, "run", lambda command, check: subprocess.CompletedProcess(command, 0))
        monkeypatch.setattr(verifier.metadata, "version", lambda name: next(answers))
        monkeypatch.setattr(verifier.importlib.util, "find_spec", lambda name: installed)
        return verifier.main(["--workspace", str(tmp_path), "--tag", "v0.3.0"])

    return run


def test_accepts_both_distributions_at_tag_version(release, capsys: pytest.CaptureFixture[str]) -> None:
    """A wheel and a source distribution that install the tagged version pass, and both are reported."""
    assert release([WHEEL, SDIST], ["0.3.0", "0.3.0"]) == 0
    out = capsys.readouterr().out
    assert WHEEL in out
    assert SDIST in out


@pytest.mark.parametrize(
    ("names", "versions", "reason"),
    [
        pytest.param([WHEEL, SDIST], ["0.3.1"], f"{WHEEL} version '0.3.1'", id="wheel-version"),
        pytest.param([WHEEL, SDIST], ["0.3.0", "0.3.1"], f"{SDIST} version '0.3.1'", id="sdist-version"),
        pytest.param([WHEEL], ["0.3.0"], "no *.tar.gz distribution", id="missing-sdist"),
        pytest.param([SDIST], [], "no *.whl distribution", id="missing-wheel"),
    ],
)
def test_rejects_release_that_does_not_match_tag(
    release, capsys: pytest.CaptureFixture[str], names: list[str], versions: list[str], reason: str
) -> None:
    """Either distribution carrying another version, or not being built, stops the release."""
    assert release(names, versions) == 1
    assert reason in capsys.readouterr().err


def test_rejects_import_served_by_checkout(release, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An import resolving into the checkout would verify the working tree, not the distribution."""
    shadow = tmp_path / "src" / "torch_linear_assignment" / "__init__.py"

    assert release([WHEEL, SDIST], ["0.3.0"], origin=shadow) == 1
    assert "shadowed by the checkout" in capsys.readouterr().err
