"""Tests for the link check on the built wheel's long description."""

import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "check_wheel_description_links.py"
RAW = "https://raw.githubusercontent.com/org/repo/abc123"
REWRITTEN = f"# Title\n\n![x]({RAW}/docs/chart.svg)\n\n[top](#title) [site](https://example.com)\n"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """Load the CI script by path; it is not an importable package module."""
    spec = importlib.util.spec_from_file_location("check_wheel_description_links", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def check(checker: ModuleType, tmp_path: Path):
    """Build a checkout and a wheel carrying the description, then run the check on them."""

    def run(description: str) -> int:
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "chart.svg").write_text("<svg/>")
        (tmp_path / "LICENSE").write_text("")
        (tmp_path / "dist").mkdir()
        metadata = f"Metadata-Version: 2.4\nName: demo\nVersion: 1\n\n{description}"
        with zipfile.ZipFile(tmp_path / "dist" / "demo-1-py3-none-any.whl", "w") as archive:
            archive.writestr("demo-1.dist-info/METADATA", metadata.encode("utf-8"))
        return checker.main(
            ["--repo", "org/repo", "--ref", "abc123", "--dist", str(tmp_path / "dist"), "--root", str(tmp_path)]
        )

    return run


@pytest.mark.parametrize(
    "extra",
    ["", "\n```md\n![x](docs/chart.svg)\n```\n", '\n<!-- <img src="docs/chart.svg"> -->\n'],
)
def test_accepts_absolute_links(check, extra: str) -> None:
    """Rewritten, external and in-page links pass, and so does link-like text in code or a comment."""
    assert check(REWRITTEN + extra) == 0


@pytest.mark.parametrize(
    "extra",
    ["\n![x](./docs/chart.svg)\n", "\n<img src='docs/chart.svg'>\n", "\n[licence](LICENSE)\n"],
)
def test_rejects_relative_link(check, capsys: pytest.CaptureFixture[str], extra: str) -> None:
    """Any destination PyPI cannot resolve fails, whatever its Markdown or HTML spelling."""
    assert check(REWRITTEN + extra) == 1
    assert "relative links survived" in capsys.readouterr().err


def test_rejects_description_without_rewritten_image(check, capsys: pytest.CaptureFixture[str]) -> None:
    """A wheel built before the rewriter ran has no pinned image link and fails."""
    assert check("# Title\n\nNo image.\n") == 1
    assert "no rewritten image link" in capsys.readouterr().err


def test_rejects_directory_without_wheel(
    checker: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A build that produced no wheel fails with that reason instead of passing on nothing."""
    assert checker.main(["--repo", "org/repo", "--ref", "abc123", "--dist", str(tmp_path)]) == 1
    assert "no wheel" in capsys.readouterr().err
