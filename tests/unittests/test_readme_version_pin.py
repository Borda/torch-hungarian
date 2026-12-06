"""Exercise the Colab version pin check against temporary and repository files."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_readme_version_pin.py"
TRITON = '!make benchmark BENCHMARK_ARGS="--expect-package-version 0.3.0 --expect-implementation triton"\n'
LEGACY = (
    '!make benchmark BENCHMARK_ARGS="--label pypi-0.0.6 --expect-package-version 0.0.6 '
    '--expect-implementation legacy_cuda"\n'
)


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Load the local hook script by path for direct calls to its entry point."""
    spec = importlib.util.spec_from_file_location("check_readme_version_pin", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _input_args(tmp_path: Path, readme: str, package_init: str = '__version__ = "0.3.0"\n') -> list[str]:
    """Write isolated inputs and return the arguments that select them."""
    readme_path = tmp_path / "README.md"
    init_path = tmp_path / "__init__.py"
    readme_path.write_text(readme, encoding="utf-8")
    init_path.write_text(package_init, encoding="utf-8")
    return ["--readme", str(readme_path), "--init", str(init_path)]


def test_matching_triton_pin_passes(checker: ModuleType, tmp_path: Path) -> None:
    """Accept a Triton pin equal to the package version."""
    assert checker.main(_input_args(tmp_path, TRITON)) == 0


def test_mismatched_triton_pin_reports_location_and_versions(
    checker: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Identify the stale pin's location, actual value and required value."""
    readme = "# Colab\n" + TRITON.replace("0.3.0", "0.2.0")
    assert checker.main(_input_args(tmp_path, readme)) == 1
    error = capsys.readouterr().err
    assert f"{tmp_path / 'README.md'}:2:" in error
    assert "found 0.2.0" in error
    assert "expected 0.3.0" in error


def test_legacy_pin_is_ignored(checker: ModuleType, tmp_path: Path) -> None:
    """Allow the intentionally older legacy pin alongside the matching Triton pin."""
    assert checker.main(_input_args(tmp_path, LEGACY + TRITON)) == 0


def test_missing_triton_pin_reports_readme(
    checker: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require both flags on one line even when a legacy cell supplies a version."""
    readme = LEGACY + '!make benchmark BENCHMARK_ARGS="--expect-implementation triton"\n'
    assert checker.main(_input_args(tmp_path, readme)) == 1
    error = capsys.readouterr().err
    assert str(tmp_path / "README.md") in error
    assert "missing" in error
    assert "--expect-package-version" in error
    assert "--expect-implementation triton" in error


def test_missing_version_assignment_reports_init(
    checker: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require a version assignment instead of accepting a commented example."""
    assert checker.main(_input_args(tmp_path, TRITON, '# __version__ = "0.3.0"\n')) == 1
    error = capsys.readouterr().err
    assert str(tmp_path / "__init__.py") in error
    assert "missing" in error
    assert "__version__" in error
