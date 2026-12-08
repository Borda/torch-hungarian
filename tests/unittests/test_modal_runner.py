"""Tests for the Modal GPU runner's local logic; none needs a GPU, Modal, or Modal credentials."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / ".modal" / "runner.py"
COMMIT = "c" * 40

pytestmark = pytest.mark.skipif(
    not RUNNER.is_file(), reason="a stripped copy of the checkout, such as the Modal GPU image, has no .modal"
)


class _StubApp:
    """Stand-in for ``modal.App`` whose decorators return the function itself, keeping it callable here."""

    def __init__(self, name: str, image: object = None) -> None:
        self.name = name

    def function(self, **options: object) -> Callable:
        def register(function: Callable) -> Callable:
            function.modal_options = options
            return function

        return register

    def local_entrypoint(self) -> Callable:
        return lambda function: function


@pytest.fixture
def load_runner(monkeypatch: pytest.MonkeyPatch) -> Callable[..., ModuleType]:
    """Return a loader that imports the runner with a stub ``modal`` and the given environment.

    The runner reads ``MODAL_GPU`` when it is imported, so each test loads its own copy.
    """

    def load(**environment: str) -> ModuleType:
        for key in ("MODAL_GPU", "MODAL_GPU_FALLBACKS"):
            monkeypatch.delenv(key, raising=False)
        for key, value in environment.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Image=MagicMock(), App=_StubApp))
        spec = importlib.util.spec_from_file_location("torch_hungarian_modal_runner", RUNNER)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


def _remote(result: dict) -> SimpleNamespace:
    """A Modal function stand-in whose ``remote`` call returns ``result``."""
    return SimpleNamespace(remote=lambda **kwargs: result)


# --- an incomplete A/B fails the run --------------------------------------------------------------


@patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=""))
def test_revision_ab_forwards_call_and_validation(
    comparison, load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Modal comparison forwards the requested call and validation mode to its driver."""
    runner = load_runner()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "REMOTE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_describe_environment", lambda: None)
    monkeypatch.setattr(runner, "_gpu_gate_failure", lambda min_devices: None)
    monkeypatch.setattr(runner, "_device_label", lambda: "NVIDIA L4")

    runner.run_revision_ab(COMMIT, "d" * 40, "--call indices --validate=off")

    comparison.assert_called_once()
    assert comparison.call_args.args[0][-3:] == ["--call", "indices", "--validate=off"]


def test_revision_ab_with_a_nonzero_exit_fails_even_with_records(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The remote side fails a comparison that exited nonzero, such as an INCOMPLETE verdict, despite its records."""
    runner = load_runner()
    # The remote function changes into the project directory; restore the session's directory afterwards.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "REMOTE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_describe_environment", lambda: None)
    monkeypatch.setattr(runner, "_gpu_gate_failure", lambda min_devices: None)
    monkeypatch.setattr(runner, "_device_label", lambda: "NVIDIA L4")

    def comparison(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        output_dir = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--output-dir=")))
        (output_dir / "benchmark-ab.jsonl").write_text('{"status": "measured"}\n')
        (output_dir / "benchmark-ab.txt").write_text("INCOMPLETE: wide lacks full matched shape coverage\n")
        return subprocess.CompletedProcess(command, 3, stdout="")

    monkeypatch.setattr(runner.subprocess, "run", comparison)
    result = runner.run_revision_ab(COMMIT, "d" * 40)
    assert (result["returncode"], result["success"]) == (3, False)
    assert result["summary"].startswith("INCOMPLETE")


def test_failed_revision_ab_exits_nonzero_and_keeps_its_tables(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locally, a failed comparison exits with its code after saving the tables that explain it."""
    runner = load_runner()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=COMMIT)
    )
    runner.run_revision_ab = _remote(
        {"returncode": 3, "success": False, "pytest_output": "{}\n", "summary": "INCOMPLETE: wide\n", "device": "L4"}
    )
    with pytest.raises(SystemExit) as raised:
        runner._dispatch_revision_ab("d" * 40, "")
    assert raised.value.code == 3
    assert "INCOMPLETE: wide" in (tmp_path / "test-outputs" / "benchmark-ab.txt").read_text()


# --- a test run where no test passed fails ---------------------------------------------------------


def _run_tests_on(runner: ModuleType, project: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> dict:
    """Run the real pytest through ``run_tests`` on one test file written into ``project``."""
    (project / "test_sample.py").write_text(source)
    monkeypatch.setattr(runner, "REMOTE_PROJECT_DIR", str(project))
    monkeypatch.setattr(runner, "_describe_environment", lambda: None)
    monkeypatch.setattr(runner, "_gpu_gate_failure", lambda min_devices: None)
    monkeypatch.setattr(runner, "_device_label", lambda: "NVIDIA L4")
    # The runner calls ``pytest`` from PATH, as the container does; use this interpreter's.
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.chdir(project)
    return runner.run_tests("test_sample.py", "-q -p no:cacheprovider")


_SKIPPED = "import pytest\n\n\n@pytest.mark.skip(reason='needs CUDA')\ndef test_kernel():\n    pass\n"
_ONE_PASSES = _SKIPPED + "\n\ndef test_host():\n    pass\n"


def test_run_tests_fails_when_every_selected_test_skips(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pytest exits 0 when everything skips, but such a run proves nothing on the GPU."""
    result = _run_tests_on(load_runner(), tmp_path, monkeypatch, _SKIPPED)
    assert result["success"] is False
    assert result["returncode"] == 5
    assert "no selected test passed" in result["failure"]
    assert result["totals"].split(" in ")[0] == "1 skipped"


def test_run_tests_passes_when_a_test_passes(load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One passed test beside skipped ones is a real result."""
    result = _run_tests_on(load_runner(), tmp_path, monkeypatch, _ONE_PASSES)
    assert (result["returncode"], result["success"]) == (0, True)
    assert "failure" not in result
    assert result["totals"].split(" in ")[0] == "1 passed, 1 skipped"


def test_run_tests_returns_totals_on_pytest_failure(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the JUnit totals when pytest exits with a test failure."""
    source = _ONE_PASSES + "\n\ndef test_failure():\n    assert False\n"
    result = _run_tests_on(load_runner(), tmp_path, monkeypatch, source)
    assert (result["returncode"], result["success"]) == (1, False)
    assert result["totals"].split(" in ")[0] == "1 failed, 1 passed, 1 skipped"


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        pytest.param(None, "no readable JUnit report", id="missing"),
        pytest.param("<testsuites><testsuite", "no readable JUnit report", id="truncated"),
        pytest.param('<testsuite tests="x"/>', "no readable JUnit report", id="bad-count"),
        pytest.param("<testsuites/>", "no selected test passed", id="no-suite"),
        pytest.param(
            '<testsuite tests="3" failures="0" errors="1" skipped="2"/>', "no selected test passed", id="none-passed"
        ),
    ],
)
def test_no_passed_test_reason_fails_closed(load_runner, tmp_path: Path, content: str | None, reason: str) -> None:
    """A missing, unreadable or empty report never counts as a passed test."""
    report = tmp_path / "junit.xml"
    if content is not None:
        report.write_text(content)
    _, failure = load_runner()._junit_report_summary(report)
    assert failure is not None
    assert reason in failure


def test_local_entrypoint_exits_nonzero_when_no_test_passed(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job fails with the remote code, and the saved log says why."""
    runner = load_runner()
    monkeypatch.chdir(tmp_path)
    runner.run_tests = _remote(
        {
            "returncode": 5,
            "success": False,
            "pytest_output": "1 skipped in 0.01s\n",
            "totals": "1 skipped in 0.01s",
            "failure": "no selected test passed",
        }
    )
    with pytest.raises(SystemExit) as raised:
        runner.main()
    assert raised.value.code == 5
    assert "NO TEST PASSED: no selected test passed" in (tmp_path / "test-outputs" / "pytest-output.log").read_text()
    assert (tmp_path / "test-outputs" / "pytest-totals.txt").read_text(encoding="utf-8") == "1 skipped in 0.01s\n"


def test_local_entrypoint_never_exits_zero_for_a_failed_run(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed result that carries a zero code still fails the job."""
    runner = load_runner()
    monkeypatch.chdir(tmp_path)
    totals = tmp_path / "test-outputs" / "pytest-totals.txt"
    totals.parent.mkdir()
    totals.write_text("99 passed in 1.00s\n", encoding="utf-8")
    runner.run_tests = _remote({"returncode": 0, "success": False, "pytest_output": "log\n"})
    with pytest.raises(SystemExit) as raised:
        runner.main()
    assert raised.value.code == 1
    assert not totals.exists()
