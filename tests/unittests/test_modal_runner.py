"""Tests for the Modal GPU runner's local logic; none needs a GPU, Modal, or Modal credentials."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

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


def _refuse_remote(**kwargs: object) -> None:
    raise AssertionError("the remote function must not be called")


# --- one GPU type per benchmark -------------------------------------------------------------------


def test_benchmark_gpu_is_one_type_while_the_test_lane_keeps_its_fallbacks(load_runner) -> None:
    """The default L4 request lets tests fall back, while a benchmark asks for L4 alone."""
    runner = load_runner()
    assert runner.TEST_GPU == ["L4", "A10", "L40S"]
    assert runner.BENCHMARK_GPU == "L4"
    assert runner.run_benchmark.modal_options["gpu"] == "L4"
    assert runner.run_revision_ab.modal_options["gpu"] == "L4"
    assert load_runner(MODAL_GPU="L4:2").BENCHMARK_GPU == "L4:2"


@pytest.mark.parametrize("dispatch", ["benchmark", "ab"])
def test_benchmark_refuses_a_gpu_list(load_runner, dispatch: str) -> None:
    """A comma-separated MODAL_GPU could land a benchmark on another type, so no benchmark is dispatched."""
    runner = load_runner(MODAL_GPU="L4,A10")
    assert runner.TEST_GPU == ["L4", "A10"]
    assert runner.run_benchmark.modal_options["gpu"] == "L4"
    runner.run_benchmark = runner.run_revision_ab = SimpleNamespace(remote=_refuse_remote)
    with pytest.raises(SystemExit, match="needs exactly one"):
        if dispatch == "benchmark":
            runner._dispatch_benchmark("rfdetr", "")
        else:
            runner._dispatch_revision_ab(COMMIT, "")


@pytest.mark.parametrize("dispatch", ["benchmark", "ab"])
def test_benchmark_refuses_more_than_one_device(load_runner, monkeypatch: pytest.MonkeyPatch, dispatch: str) -> None:
    """A benchmark measures one device, so a device count such as L4:2 would only add idle GPUs to the run."""
    runner = load_runner(MODAL_GPU="L4:2")
    monkeypatch.setattr(
        runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=COMMIT)
    )
    runner.run_benchmark = runner.run_revision_ab = SimpleNamespace(remote=_refuse_remote)
    with pytest.raises(SystemExit, match="measures one device"):
        if dispatch == "benchmark":
            runner._dispatch_benchmark("rfdetr", "")
        else:
            runner._dispatch_revision_ab("d" * 40, "")


def test_benchmark_accepts_an_explicit_single_device(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A count of one is still one device, so the benchmark runs."""
    runner = load_runner(MODAL_GPU="L4:1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=COMMIT)
    )
    runner.run_benchmark = _remote(
        {"returncode": 0, "success": True, "pytest_output": "{}\n", "summary": "table\n", "device": "NVIDIA L4"}
    )
    runner._dispatch_benchmark("rfdetr", "")
    table = (tmp_path / "test-outputs" / "benchmark-rfdetr.txt").read_text()
    assert table.splitlines()[0] == "GPU: NVIDIA L4 (requested L4:1)"


def test_benchmark_table_names_the_device_that_ran(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The saved table and the log name the device the container got, beside the request."""
    runner = load_runner(MODAL_GPU="A100")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=COMMIT)
    )
    runner.run_benchmark = _remote(
        {
            "returncode": 0,
            "success": True,
            "pytest_output": "{}\n",
            "summary": "table\n",
            "device": "NVIDIA A100-SXM4-80GB",
        }
    )
    runner._dispatch_benchmark("rfdetr", "")
    table = (tmp_path / "test-outputs" / "benchmark-rfdetr.txt").read_text()
    assert table.splitlines()[0] == "GPU: NVIDIA A100-SXM4-80GB (requested A100)"
    assert table.endswith("table\n")
    assert "GPU: NVIDIA A100-SXM4-80GB (requested A100)" in capsys.readouterr().out


def test_device_label_counts_repeated_devices(load_runner, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two identical devices read as one name with a count; no CUDA reads as such."""
    import torch

    runner = load_runner()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runner._device_label() == "no CUDA device"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA L4")
    assert runner._device_label() == "2 x NVIDIA L4"


# --- an incomplete A/B fails the run --------------------------------------------------------------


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


def test_run_tests_passes_when_a_test_passes(load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One passed test beside skipped ones is a real result."""
    result = _run_tests_on(load_runner(), tmp_path, monkeypatch, _ONE_PASSES)
    assert (result["returncode"], result["success"]) == (0, True)
    assert "failure" not in result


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
    assert reason in load_runner()._no_passed_test_reason(report)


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
            "failure": "no selected test passed",
        }
    )
    with pytest.raises(SystemExit) as raised:
        runner.main()
    assert raised.value.code == 5
    assert "NO TEST PASSED: no selected test passed" in (tmp_path / "test-outputs" / "pytest-output.log").read_text()


def test_local_entrypoint_never_exits_zero_for_a_failed_run(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed result that carries a zero code still fails the job."""
    runner = load_runner()
    monkeypatch.chdir(tmp_path)
    runner.run_tests = _remote({"returncode": 0, "success": False, "pytest_output": "log\n"})
    with pytest.raises(SystemExit) as raised:
        runner.main()
    assert raised.value.code == 1


def test_benchmark_output_omits_table_when_stdout_is_blank(
    load_runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remove any old table while retaining the records after a run without table output."""
    runner = load_runner()
    monkeypatch.setattr(runner, "BENCHMARK_OUTPUT_DIR", tmp_path)
    output = tmp_path / "benchmark-wide.txt"
    output.write_text("stale table", encoding="utf-8")
    result = {"pytest_output": '{"status": "measured"}\n', "summary": " \n", "device": "L4"}
    assert runner._save_benchmark_outputs("wide", result, "No table") is None
    assert not output.exists()
    assert output.with_suffix(".jsonl").read_text(encoding="utf-8") == result["pytest_output"]
