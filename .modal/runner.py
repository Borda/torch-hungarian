"""Run the GPU tests and benchmarks on Modal's NVIDIA hardware.

Ported from https://github.com/Borda/affordable-GPU-CI.
Run with ``modal run .modal/runner.py``. See ``.modal/README.md`` for usage.
The runner saves logs and benchmark records in ``test-outputs/`` for CI and local use.
An ineligible GPU fails the run, as does a pytest run with no passing test.
"""

import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import TypedDict
from xml.etree import ElementTree

import modal

#: Modal application name; stable so runs group together in the Modal dashboard.
APP_NAME = "torch-hungarian-gpu-tests"

_PRIMARY_GPU = (os.environ.get("MODAL_GPU") or "L4").strip()
_GPU_TYPE, _COLON, _COUNT = _PRIMARY_GPU.partition(":")
# Benchmarks time one device. The L4 test fallbacks keep the requested device count.
BENCHMARK_GPU = _GPU_TYPE.strip()
_SUFFIX = _COLON + _COUNT
TEST_GPU = [_PRIMARY_GPU, f"A10{_SUFFIX}", f"L40S{_SUFFIX}"] if BENCHMARK_GPU.upper() == "L4" else _PRIMARY_GPU

#: Python version of the container image.
PYTHON_VERSION = os.environ.get("MODAL_PYTHON_VERSION", "3.12")

#: Lowest compute capability the Triton backend supports.
MINIMUM_COMPUTE_CAPABILITY = (8, 0)

#: Lowest PyTorch version the Triton backend supports.
MINIMUM_TORCH_VERSION = (2, 4)

#: Where the checkout is copied inside the container.
REMOTE_PROJECT_DIR = "/root/project"

#: Captured pytest log, relative to the project directory on both sides.
OUTPUT_LOG_PATH = Path("test-outputs") / "pytest-output.log"

#: JUnit-derived totals written alongside the local log for the workflow comment.
TOTALS_PATH = OUTPUT_LOG_PATH.with_name("pytest-totals.txt")

#: JUnit XML report pytest writes in the container, read for the totals and pass gate.
JUNIT_REPORT_PATH = Path("test-outputs") / "pytest-junit.xml"

#: Return code of a test run that pytest ended cleanly but where no test passed. It is pytest's own code
#: for a run that collected no test, because a run where every test skipped proves just as little.
NO_TEST_PASSED_RETURNCODE = 5

#: Hard safety limit; the suite runs in minutes, so this only catches a hang.
RUN_TIMEOUT_SECONDS = 3600

#: Captured benchmark records, relative to the project directory on both sides.
BENCHMARK_OUTPUT_DIR = Path("test-outputs")

#: Benchmark presets the lane may run; each records validation-off solver time beside the public call.
#: GitHub Actions selects ``readme`` only by explicit dispatch. The label lane runs ``rfdetr`` and ``wide``.
BENCHMARK_PRESETS = ("rfdetr", "wide", "readme")

#: Arguments a preset always runs with, placed before the caller's tuning so the caller can still
#: override them. ``readme`` measures the README workloads in five fresh-process rounds with
#: three warmup calls and thirty timed repetitions.
_PRESET_DEFAULT_ARGS: dict[str, tuple[str, ...]] = {
    "readme": ("--process-rounds", "5", "--warmup", "3", "--repetitions", "30"),
}

#: Benchmark mode that compares two revisions in one container instead of measuring one checkout.
AB_PRESET = "ab"

#: The comparison runs three passes of two presets in fresh processes, so it gets more time than one preset.
AB_TIMEOUT_SECONDS = 4 * 3600

#: Tuning the comparison accepts; the reference and primary candidate come from the lane.
_AB_ALLOWED_ARGUMENTS = {
    "--process-rounds",
    "--gain-threshold",
    "--gain-presets",
    "--guard",
    "--median-guard",
    "--extra-candidates",
    "--presets",
    "--call",
    "--validate",
}

_SEPARATOR = "=" * 80

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .apt_install("git", "make")
    .pip_install("uv")
    # The dependency layer comes first and sees only pyproject.toml, so Modal reuses it until a
    # dependency pin changes; a source change only rebuilds the small layers after it. copy=True
    # is required because these files are used during the build.
    .add_local_file("pyproject.toml", remote_path=f"{REMOTE_PROJECT_DIR}/pyproject.toml", copy=True)
    .workdir(REMOTE_PROJECT_DIR)
    # The pinned develop group installs the CUDA PyTorch wheel and Triton, so
    # the container needs no CUDA base image of its own. The rfdetr group adds
    # the RF-DETR integration tests.
    .run_commands("uv pip install --system --group develop --group rfdetr")
    .add_local_dir(
        ".",
        remote_path=REMOTE_PROJECT_DIR,
        copy=True,
        ignore=[
            ".git",
            ".pytest_cache",
            ".venv",
            "__pycache__",
            "*.pyc",
            "*.egg-info",
            "*.log",
            "build",
            "dist",
            "test-outputs",
            ".modal",
        ],
    )
    # Installing the checkout last replaces any released torch-hungarian that an rfdetr dependency
    # pulled in. The check verifies the imports, the checkout origin and the RF-DETR version.
    .run_commands("uv pip install --system -e .", "make check-rfdetr PYTHON=python")
)

app = modal.App(APP_NAME, image=image)


class RunResult(TypedDict, total=False):
    """Payload returned across the Modal boundary, so it stays a plain dict."""

    returncode: int
    success: bool
    gate_failure: str
    failure: str
    pytest_output: str
    totals: str
    summary: str
    device: str


def _gpu_gate_failure(min_devices: int) -> str | None:
    """Report why the GPU lane cannot honestly run, or ``None`` when it can.

    Args:
        min_devices: How many eligible CUDA devices the run requires.

    Returns:
        A human-readable reason, or ``None`` when the host is eligible.
    """
    import importlib.util
    import re

    import torch

    if not torch.cuda.is_available():
        return "no CUDA device is available"
    if torch.version.cuda is None:
        return "the installed PyTorch build has no CUDA support"
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if version is None or tuple(map(int, version.groups())) < MINIMUM_TORCH_VERSION:
        return f"PyTorch {torch.__version__} is older than the required 2.4"
    if importlib.util.find_spec("triton") is None:
        return "the triton package is not installed"
    eligible = [
        index
        for index in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(index) >= MINIMUM_COMPUTE_CAPABILITY
    ]
    if len(eligible) < min_devices:
        return (
            f"{min_devices} device(s) with compute capability >= 8.0 are required; "
            f"{len(eligible)} of {torch.cuda.device_count()} visible device(s) qualify"
        )
    return None


def _describe_environment() -> None:
    """Print the versions and devices that the run is about to be judged on."""
    import importlib.util
    from importlib import metadata

    import torch

    triton = metadata.version("triton") if importlib.util.find_spec("triton") else "unavailable"
    lines = [
        _SEPARATOR,
        "GPU ENVIRONMENT",
        _SEPARATOR,
        f"Torch: {torch.__version__} | Torch CUDA: {torch.version.cuda} | Triton: {triton}",
        f"CUDA available: {torch.cuda.is_available()} | device count: {torch.cuda.device_count()}",
    ]
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        capability = torch.cuda.get_device_capability(index)
        lines.append(
            f"GPU {index}: {properties.name} | sm_{capability[0]}{capability[1]} | "
            f"{properties.total_memory / 1e9:.2f} GB | {properties.multi_processor_count} SMs"
        )
    lines.append(_SEPARATOR)
    print("\n".join(lines))


def _device_label() -> str:
    """Name the CUDA devices the container actually got, so a result shows the hardware, not the request.

    Returns:
        The device names, with a count for repeated ones, such as ``2 x NVIDIA L4``.
    """
    import torch

    if not torch.cuda.is_available():
        return "no CUDA device"
    names = Counter(torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count()))
    return ", ".join(name if count == 1 else f"{count} x {name}" for name, count in names.items())


def _junit_report_summary(report: Path) -> tuple[str | None, str | None]:
    """Read pytest's totals and the reason no pass was proven, if any.

    The project's strict ``xfail`` setting makes an unexpected pass fail the pytest run. An XFAIL is
    recorded as skipped in the JUnit report and does not count as a pass.

    Args:
        report: JUnit XML report pytest wrote for the run.

    Returns:
        The formatted totals if the report is readable, and a reason if it proves no pass.
    """
    try:
        suites = list(ElementTree.parse(report).getroot().iter("testsuite"))
        tests = sum(int(suite.get("tests", "0")) for suite in suites)
        failed = sum(int(suite.get("failures", "0")) for suite in suites)
        errors = sum(int(suite.get("errors", "0")) for suite in suites)
        skipped = sum(int(suite.get("skipped", "0")) for suite in suites)
        duration = sum(float(suite.get("time", "0")) for suite in suites)
    except (OSError, ElementTree.ParseError, ValueError) as error:
        return None, f"pytest left no readable JUnit report at {report}, so no passed test is proven: {error}"

    passed = tests - failed - errors - skipped
    # Match pytest's terminal order for the outcomes recorded in JUnit.
    outcomes = (
        (failed, "failed"),
        (passed, "passed"),
        (skipped, "skipped"),
        (errors, "error" if errors == 1 else "errors"),
    )
    counts = ", ".join(f"{count} {label}" for count, label in outcomes if count > 0) or "no tests ran"
    totals = f"{counts} in {duration:.2f}s"
    if passed <= 0:
        return totals, "no selected test passed: every one skipped or none ran, so the run proves nothing on this GPU"
    return totals, None


def _run_pytest(test_path: str, pytest_args: str) -> tuple[int, str]:
    """Run pytest, streaming its output while collecting it for the caller.

    The JUnit report option comes after the caller's arguments, so it overrides any report path they set.

    Args:
        test_path: Path handed to pytest.
        pytest_args: Extra pytest arguments, parsed with shell quoting rules.

    Returns:
        The pytest exit code and its combined output.
    """
    junit_report = Path(REMOTE_PROJECT_DIR) / JUNIT_REPORT_PATH
    junit_report.parent.mkdir(parents=True, exist_ok=True)
    junit_report.unlink(missing_ok=True)
    command = ["pytest", test_path, *shlex.split(pytest_args), "--color=no", f"--junitxml={junit_report}"]
    print(f"{_SEPARATOR}\nRUNNING: {' '.join(command)}\n{_SEPARATOR}")

    output_file = Path(REMOTE_PROJECT_DIR) / OUTPUT_LOG_PATH
    output_file.parent.mkdir(parents=True, exist_ok=True)

    collected: list[str] = []
    with open(output_file, "w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=REMOTE_PROJECT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("failed to capture the pytest output stream")
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
            collected.append(line)
        process.wait()

    return process.returncode, "".join(collected)


def _prepare_run(min_devices: int, *, benchmark: bool = False) -> tuple[str, RunResult | None]:
    """Describe the remote host and return a failed result if it is ineligible."""
    os.chdir(REMOTE_PROJECT_DIR)
    _describe_environment()
    device = _device_label()
    gate_failure = _gpu_gate_failure(min_devices)
    if gate_failure is None:
        return device, None
    print(f"{_SEPARATOR}\nGPU GATE FAILED: {gate_failure}\n{_SEPARATOR}")
    output = json.dumps({"status": "gpu_ineligible", "details": [gate_failure]}) + "\n" if benchmark else ""
    return device, {
        "returncode": 1,
        "success": False,
        "gate_failure": gate_failure,
        "pytest_output": output,
        "device": device,
    }


@app.function(gpu=TEST_GPU, timeout=RUN_TIMEOUT_SECONDS)
def run_tests(test_path: str = "tests/", pytest_args: str = "-v", min_devices: int = 1) -> RunResult:
    """Run pytest on an eligible GPU and fail if no test passed."""
    device, failure_result = _prepare_run(min_devices)
    if failure_result is not None:
        return failure_result

    returncode, output = _run_pytest(test_path, pytest_args)
    totals, failure = _junit_report_summary(Path(REMOTE_PROJECT_DIR) / JUNIT_REPORT_PATH)
    result: RunResult = {
        "returncode": returncode,
        "success": returncode == 0,
        "pytest_output": output,
        "device": device,
    }
    if totals is not None:
        result["totals"] = totals
    if returncode == 0 and failure:
        print(f"{_SEPARATOR}\nNO TEST PASSED: {failure}\n{_SEPARATOR}")
        result.update(returncode=NO_TEST_PASSED_RETURNCODE, success=False, failure=failure)
    print(f"{_SEPARATOR}\nEXIT CODE: {result['returncode']}\n{_SEPARATOR}")
    return result


def _run_benchmark_command(
    command: list[str],
    output: Path,
    device: str,
    *,
    environment: dict[str, str] | None = None,
    summary_path: Path | None = None,
) -> RunResult:
    """Run the benchmark driver and collect its records and table, even on failure."""
    print(f"{_SEPARATOR}\nRUNNING: {' '.join(command)}\n{_SEPARATOR}")
    # Capture only stdout: it carries the results table, while the progress bar stays on stderr.
    process = subprocess.run(
        command, cwd=REMOTE_PROJECT_DIR, env=environment, check=False, stdout=subprocess.PIPE, text=True
    )
    print(process.stdout, end="")
    records = output.read_text() if output.exists() else ""
    summary = summary_path.read_text() if summary_path is not None and summary_path.exists() else process.stdout
    print(f"{_SEPARATOR}\nEXIT CODE: {process.returncode}\n{_SEPARATOR}")
    return {
        "returncode": process.returncode,
        # A nonzero exit or empty records file means the run did not leave evidence of a complete measurement.
        "success": process.returncode == 0 and bool(records.strip()),
        "pytest_output": records,
        "summary": summary,
        "device": device,
    }


@app.function(gpu=BENCHMARK_GPU, timeout=RUN_TIMEOUT_SECONDS)
def run_benchmark(preset: str, benchmark_args: str = "", git_revision: str = "") -> RunResult:
    """Measure one preset in fresh processes and return its records and results table."""
    device, failure_result = _prepare_run(1, benchmark=True)
    if failure_result is not None:
        return failure_result

    output = Path(REMOTE_PROJECT_DIR) / BENCHMARK_OUTPUT_DIR / f"benchmark-{preset}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    extra_args = shlex.split(benchmark_args)
    allowed = {"--process-rounds", "--warmup", "--repetitions", "--worker-timeout-seconds"}
    if any(arg.split("=", 1)[0] not in allowed for arg in extra_args if arg.startswith("--")):
        raise ValueError("benchmark arguments may only tune rounds, warmup, repetitions, and timeout")
    output.unlink(missing_ok=True)
    command = [
        sys.executable,
        "benchmarks/benchmark.py",
        "--preset",
        preset,
        "--backends",
        "scipy,public_cuda,triton",
        "--dtypes",
        "float32",
        "--expect-implementation",
        "triton",
        "--output",
        str(output),
        *_PRESET_DEFAULT_ARGS.get(preset, ()),
        *extra_args,
    ]
    environment = {**os.environ, "TLA_BENCHMARK_GIT_REVISION": git_revision} if git_revision else None
    return _run_benchmark_command(command, output, device, environment=environment)


@app.function(gpu=BENCHMARK_GPU, timeout=AB_TIMEOUT_SECONDS)
def run_revision_ab(reference: str, candidate: str, benchmark_args: str = "") -> RunResult:
    """Compare two revisions on one GPU with a reference repeat to measure drift."""
    device, failure_result = _prepare_run(1, benchmark=True)
    if failure_result is not None:
        return failure_result

    extra_args = shlex.split(benchmark_args)
    if any(arg.split("=", 1)[0] not in _AB_ALLOWED_ARGUMENTS for arg in extra_args if arg.startswith("--")):
        raise ValueError(f"comparison arguments may only be {', '.join(sorted(_AB_ALLOWED_ARGUMENTS))}")
    output_dir = Path(REMOTE_PROJECT_DIR) / BENCHMARK_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "benchmark-ab.jsonl"
    summary_path = output.with_suffix(".txt")
    output.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    command = [
        sys.executable,
        "benchmarks/revision_ab.py",
        f"--reference={reference}",
        f"--candidate={candidate}",
        f"--output-dir={output_dir}",
        *extra_args,
    ]
    return _run_benchmark_command(command, output, device, summary_path=summary_path)


def _save_benchmark_outputs(name: str, result: RunResult, no_table: str) -> Path | None:
    """Save a benchmark run's records and table next to the checkout, headed by the device it ran on.

    Args:
        name: Preset name in the file names, such as ``rfdetr`` or ``ab``.
        result: What the remote run returned.
        no_table: Diagnostic to print when the run produced no table.

    Returns:
        The saved table's path, or None when no table was produced.
    """
    output = BENCHMARK_OUTPUT_DIR / f"benchmark-{name}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result.get("pytest_output") or "")
    summary = output.with_suffix(".txt")
    label = f"GPU: {result.get('device', 'unknown')} (requested {BENCHMARK_GPU})"
    gate_failure = result.get("gate_failure")
    table = result.get("summary") or ""
    if gate_failure or not table.strip():
        # This directory can be reused locally. A stale table must not be uploaded with the new records.
        summary.unlink(missing_ok=True)
        diagnostic = f"GPU gate failed: {gate_failure}" if gate_failure else no_table.rstrip()
        print(f"{label}\n{diagnostic}\nSaved records to: {output}")
        return None
    summary.write_text(f"{label}\n\n{table}")
    print(f"{label}\nSaved records to: {output} and the table to: {summary}")
    return summary


def _dispatch_benchmark(preset: str, benchmark_args: str, reference: str) -> None:
    """Run a benchmark or revision comparison remotely and save its outputs locally."""
    is_ab = preset == AB_PRESET
    if not is_ab and preset not in BENCHMARK_PRESETS:
        sys.exit(f"unknown preset {preset!r}; choose from {', '.join(BENCHMARK_PRESETS)}")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if is_ab:
        if len(reference) != 40 or len(revision) != 40:
            sys.exit("the A/B needs --ab-reference as a full 40-character commit and a checkout whose HEAD is a commit")
        print(
            f"{_SEPARATOR}\nGPU REVISION A/B\n{_SEPARATOR}\n"
            f"GPU request: {BENCHMARK_GPU} | reference: {reference} | candidate: {revision}"
        )
        result = run_revision_ab.remote(reference=reference, candidate=revision, benchmark_args=benchmark_args)
        no_table = "The comparison printed no table; see the run log."
        no_records = "The comparison produced no records"
        passed = "The comparison passed its provenance and parity checks; read the verdict lines in the tables."
    else:
        print(
            f"{_SEPARATOR}\nGPU BENCHMARK\n{_SEPARATOR}\n"
            f"GPU request: {BENCHMARK_GPU} | preset: {preset} | revision: {revision}"
        )
        result = run_benchmark.remote(preset=preset, benchmark_args=benchmark_args, git_revision=revision)
        no_table = "The benchmark printed no results table; see the run log."
        no_records = "Benchmark produced no records"
        passed = "Benchmark passed its parity and completeness gates."

    summary = _save_benchmark_outputs(preset, result, no_table)
    if not result["success"]:
        if is_ab and summary is not None and result["returncode"] and not result.get("gate_failure"):
            print(f"The comparison exited with code {result['returncode']}; see the verdict lines in {summary}.")
        sys.exit(result.get("gate_failure") or result["returncode"] or no_records)
    print(passed)


@app.local_entrypoint()
def main(
    test_path: str = "tests/",
    pytest_args: str = "-v",
    min_devices: int = 1,
    benchmark_preset: str = "",
    benchmark_args: str = "",
    ab_reference: str = "",
) -> None:
    """Dispatch pytest or a benchmark preset and save its outputs locally."""
    if benchmark_preset:
        _dispatch_benchmark(benchmark_preset, benchmark_args, ab_reference)
        return
    # A zero or negative minimum passes the device gate on any machine and reports a misleading success.
    assert min_devices >= 1, f"min_devices must be at least 1, got {min_devices}"
    print(
        f"{_SEPARATOR}\nGPU TEST RUNNER\n{_SEPARATOR}\n"
        f"GPU request: {TEST_GPU} | Python: {PYTHON_VERSION} | minimum eligible devices: {min_devices}\n"
        f"Test path: {test_path} | pytest args: {pytest_args}\n{_SEPARATOR}"
    )

    # The upload runs after failures too, including a dispatch that never returns a result.
    TOTALS_PATH.unlink(missing_ok=True)
    result = run_tests.remote(test_path=test_path, pytest_args=pytest_args, min_devices=min_devices)

    OUTPUT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_text = result.get("pytest_output") or f"GPU gate failed: {result.get('gate_failure', 'unknown reason')}\n"
    if result.get("failure"):
        log_text += f"\nNO TEST PASSED: {result['failure']}\n"
    OUTPUT_LOG_PATH.write_text(log_text)
    if "totals" in result:
        TOTALS_PATH.write_text(f"{result['totals']}\n", encoding="utf-8")
    print(f"Saved pytest output to: {OUTPUT_LOG_PATH}\nGPU used: {result.get('device', 'unknown')}")

    if not result["success"]:
        if result.get("failure"):
            print(f"NO TEST PASSED: {result['failure']}")
        # Never exit 0 for a failed run, even if a result carried a zero code by mistake.
        sys.exit(result["returncode"] or 1)
    print("All GPU tests passed.")
