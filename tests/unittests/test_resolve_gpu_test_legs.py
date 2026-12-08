"""Tests for the device counts the GPU test workflow chooses for a revision."""

import importlib.util
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "resolve_gpu_test_legs.py"
MARKED = "@pytest.mark.multi_device\ndef test_two():\n    pass\n"
NAMED = "def test_solver_isolates_two_cuda_devices():\n    pass\n"
PLAIN = "def test_one():\n    pass\n"


@pytest.fixture(scope="module")
def resolver() -> ModuleType:
    """Load the workflow script by path; it is not an importable package module."""
    spec = importlib.util.spec_from_file_location("resolve_gpu_test_legs", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """Commit one test file as the revision under test and return the step output file."""
    monkeypatch.chdir(tmp_path)

    def commit(source: str) -> Path:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_demo.py").write_text(source, encoding="utf-8")
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q"], check=True)
        subprocess.run(["git", "add", "tests"], check=True)
        subprocess.run(["git", *identity, "commit", "-q", "-m", "tests"], check=True)
        return tmp_path / "outputs.txt"

    return commit


@pytest.mark.parametrize(
    ("source", "devices", "legs", "selector"),
    [
        pytest.param(MARKED, "", "[1, 2]", "-m multi_device", id="marker-default"),
        pytest.param(NAMED, "", "[1, 2]", "-k isolates_two_cuda_devices", id="named-test-default"),
        pytest.param(PLAIN, "", "[1]", "", id="no-multi-device-tests"),
        pytest.param(MARKED, "[4]", "[4]", "-m multi_device", id="requested-count"),
    ],
)
def test_writes_leg_outputs(
    resolver: ModuleType, revision: Callable[[str], Path], source: str, devices: str, legs: str, selector: str
) -> None:
    """The matrix gets the requested counts, or the default the revision's tests allow."""
    output = revision(source)

    status = resolver.main(["--gpu", "L4", "--devices", devices, "--output", str(output)])

    assert status == 0
    assert output.read_text(encoding="utf-8") == f"legs={legs}\nmulti_selector={selector}\n"


@pytest.mark.parametrize(
    ("source", "gpu", "devices", "reason"),
    [
        pytest.param(MARKED, "L4:2", "", "without a device count", id="gpu-with-count"),
        pytest.param(MARKED, "L4", "[]", "non-empty JSON list", id="empty-list"),
        pytest.param(MARKED, "L4", "[true]", "positive integers", id="boolean-count"),
        pytest.param(MARKED, "L4", "[1, 1]", "distinct counts", id="repeated-count"),
        pytest.param(PLAIN, "L4", "[2]", "use nb_devices=[1]", id="two-devices-without-tests"),
        pytest.param(MARKED, "L4", "two", "Expecting value", id="not-json"),
    ],
)
def test_rejects_request_that_cannot_run(
    resolver: ModuleType,
    revision: Callable[[str], Path],
    capsys: pytest.CaptureFixture[str],
    source: str,
    gpu: str,
    devices: str,
    reason: str,
) -> None:
    """A bad request stops the workflow with its reason and writes no outputs, before any GPU is asked for."""
    output = revision(source)

    status = resolver.main(["--gpu", gpu, "--devices", devices, "--output", str(output)])

    assert status == 1
    assert reason in capsys.readouterr().err
    assert not output.exists()
