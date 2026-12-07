"""Run the GPU test lane on Modal's serverless NVIDIA hardware.

Ported from https://github.com/Borda/affordable-GPU-CI and adapted to this
project: the reproducible ``develop`` dependency group replaces the upstream
``tests`` group, the container starts from a slim Debian image instead of the
NGC PyTorch image because the pinned PyPI PyTorch wheel already carries CUDA,
and the run is fail-closed on GPU eligibility.

The fail-closed gate matters more here than anywhere else in the suite: every
compiled-backend test in ``tests/unittests/test_triton.py`` skips itself when the host is
ineligible, so a run on an unsupported GPU would report success while proving
nothing about the Triton kernels. The gate refuses the run instead. For the same
reason a test run also fails when pytest exits cleanly but no selected test passed,
for example when every selected test skips; the count comes from pytest's JUnit XML report.

Usage:
    modal run .modal/runner.py
    modal run .modal/runner.py --test-path tests/unittests/test_triton.py
    modal run .modal/runner.py --test-path tests/integrations/
    modal run .modal/runner.py --pytest-args "-v -k compiled"
    MODAL_GPU=L4:2 modal run .modal/runner.py --min-devices 2
    modal run .modal/runner.py --benchmark-preset rfdetr
    modal run .modal/runner.py --benchmark-preset wide --benchmark-args "--process-rounds 5"
    modal run .modal/runner.py --benchmark-preset ab --ab-reference <40-character commit>

The ``ab`` preset compares the checked-out commit with the reference commit in one container, with a
repeat of the reference for drift; see ``benchmarks/revision_ab.py``.

The default ``tests/`` path runs both ``tests/unittests`` and
``tests/integrations``. The image installs the ``rfdetr`` dependency group, so
the RF-DETR integration tests run on this lane instead of skipping. Benchmark presets write
their JSONL records to ``test-outputs/benchmark-<preset>.jsonl``.

Environment Variables:
    MODAL_GPU: GPU request passed to Modal, such as ``L4`` (the default),
        ``A100``, or ``L4:2`` for two devices. Compute capability 8.0 or newer
        is required, so ``T4`` (``sm_75``) is rejected by the gate rather than
        silently skipped. The test lane accepts a comma-separated list of types
        and a device count; a benchmark preset refuses a list and a count above
        one, because its timings are only comparable on one type and it measures
        one device, and labels its results with the device it actually ran on.
    MODAL_GPU_FALLBACKS: Comma-separated types Modal may use instead when the
        test lane asks for ``L4``; defaults to ``A10,L40S`` then and to none
        for any other ``MODAL_GPU``. An empty value turns them off. The
        benchmark lane never uses fallbacks, because timings are only
        comparable on one type.
    MODAL_PYTHON_VERSION: Python version of the container image.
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


def _gpu_types(request: str) -> list[str]:
    """Split a ``MODAL_GPU`` request into the GPU types it names, in order.

    Raises:
        ValueError: The request names no type.
    """
    types = [item.strip() for item in request.split(",") if item.strip()]
    if not types:
        raise ValueError(f"MODAL_GPU names no GPU type: {request!r}")
    return types


def _gpu_request(primary: str, fallbacks: str = "") -> str | list[str]:
    """Build Modal's ``gpu`` argument from a primary request and optional fallback types.

    A comma-separated ``primary`` is already a list. A device count on the first type, as in
    ``L4:2``, is copied to each fallback so a fallback never offers fewer devices.
    """
    types = _gpu_types(primary)
    count = types[0].partition(":")[2]
    for fallback in (item.strip() for item in fallbacks.split(",") if item.strip()):
        candidate = f"{fallback}:{count}" if count and ":" not in fallback else fallback
        if candidate.upper() not in {item.upper() for item in types}:
            types.append(candidate)
    return types if len(types) > 1 else types[0]


_PRIMARY_GPU = os.environ.get("MODAL_GPU") or "L4"

#: Fallback types tried after an ``L4`` request: A10 and L40S are also compute capability 8.0 or
#: newer, so any of them can run the suite. Any other primary type gets no fallback unless
#: ``MODAL_GPU_FALLBACKS`` names some; an empty value turns them off.
_DEFAULT_FALLBACKS = "A10,L40S" if _PRIMARY_GPU.split(":")[0].strip().upper() == "L4" else ""

#: GPU request for the tests: ``MODAL_GPU`` (default ``L4``) first, then its fallbacks.
TEST_GPU = _gpu_request(_PRIMARY_GPU, os.environ.get("MODAL_GPU_FALLBACKS", _DEFAULT_FALLBACKS))

#: Benchmarks request one device of the first type, even when invoked directly. The local entrypoint
#: refuses lists and counts above one because benchmarks measure one device and timings depend on its type.
BENCHMARK_GPU = _gpu_types(_PRIMARY_GPU)[0].partition(":")[0].strip()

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
#: three warmup calls and thirty timed repetitions, the same as ``make benchmark-readme``.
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

#: Run outside the checkout, so only the installed package can satisfy the import.
_CHECKOUT_IMPORT_CHECK = (
    "from pathlib import Path; import rfdetr.models.matcher, rfdetr.models._assignment; "
    "import torch_linear_assignment as package; "
    f"origin = Path(package.__file__).resolve(); checkout = Path({REMOTE_PROJECT_DIR!r}).resolve(); "
    "expected = checkout / 'src/torch_linear_assignment/__init__.py'; "
    "assert origin == expected, f'torch_linear_assignment is not imported from the checkout: {origin}'; "
    "print(f'torch_linear_assignment imported from {origin}')"
)

image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .apt_install("git")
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
    # pulled in. The check fails the image build unless the package is imported from the checkout,
    # so no rfdetr dependency can turn those tests into a no-op.
    .run_commands(
        "uv pip install --system -e .",
        f"cd /tmp && python -c {shlex.quote(_CHECKOUT_IMPORT_CHECK)}",
    )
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


@app.function(gpu=TEST_GPU, timeout=RUN_TIMEOUT_SECONDS)
def run_tests(test_path: str = "tests/", pytest_args: str = "-v", min_devices: int = 1) -> RunResult:
    """Run the test suite on a Modal GPU, refusing an ineligible host.

    Args:
        test_path: Path handed to pytest.
        pytest_args: Extra pytest arguments.
        min_devices: How many eligible CUDA devices the run requires.

    Returns:
        The exit code, the success flag, the captured output, the devices the run
        used, the totals when pytest left a readable JUnit report, the gate failure
        reason when the host was rejected, and the failure reason when pytest exited
        cleanly but no test passed, which also sets
        :data:`NO_TEST_PASSED_RETURNCODE`.

    Examples:
        >>> # Invoked remotely by the local entrypoint:
        >>> # modal run .modal/runner.py --test-path tests/
    """
    os.chdir(REMOTE_PROJECT_DIR)
    _describe_environment()
    device = _device_label()

    gate_failure = _gpu_gate_failure(min_devices)
    if gate_failure is not None:
        print(f"{_SEPARATOR}\nGPU GATE FAILED: {gate_failure}\n{_SEPARATOR}")
        return {"returncode": 1, "success": False, "gate_failure": gate_failure, "pytest_output": "", "device": device}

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


@app.function(gpu=BENCHMARK_GPU, timeout=RUN_TIMEOUT_SECONDS)
def run_benchmark(preset: str, benchmark_args: str = "", git_revision: str = "") -> RunResult:
    """Run one benchmark preset on a Modal GPU and return its JSONL records.

    The benchmark compares SciPy, the public call and the private Triton backend
    (all four validation modes, which the validation-overhead gate requires) in
    fresh processes, and fails closed on any
    parity mismatch or incomplete case, so a zero return code is the evidence.

    Args:
        preset: One of :data:`BENCHMARK_PRESETS`.
        benchmark_args: Extra benchmark arguments, parsed with shell quoting rules.
        git_revision: Revision of the local checkout, recorded as provenance
            because the image carries no ``.git`` directory.

    Returns:
        The exit code, the success flag, the JSONL text as ``pytest_output``, the
        printed results table as ``summary``, the devices the run used, and the
        gate failure reason when the host was rejected.

    Examples:
        >>> # modal run .modal/runner.py --benchmark-preset rfdetr
    """
    os.chdir(REMOTE_PROJECT_DIR)
    _describe_environment()
    device = _device_label()

    gate_failure = _gpu_gate_failure(1)
    if gate_failure is not None:
        print(f"{_SEPARATOR}\nGPU GATE FAILED: {gate_failure}\n{_SEPARATOR}")
        record = json.dumps({"status": "gpu_ineligible", "details": [gate_failure]}) + "\n"
        return {
            "returncode": 1,
            "success": False,
            "gate_failure": gate_failure,
            "pytest_output": record,
            "device": device,
        }

    output = Path(REMOTE_PROJECT_DIR) / BENCHMARK_OUTPUT_DIR / f"benchmark-{preset}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    extra_args = shlex.split(benchmark_args)
    allowed = {"--process-rounds", "--warmup", "--repetitions", "--worker-timeout-seconds", "--cold-cache"}
    if any(arg.split("=", 1)[0] not in allowed for arg in extra_args if arg.startswith("--")):
        raise ValueError("benchmark arguments may only tune rounds, warmup, repetitions, timeout, and cold-cache state")
    output.unlink(missing_ok=True)
    # A workload revision up to the release 0.1.0 keeps the script under tests/, so a dispatch of one still runs.
    script = (
        "benchmarks/benchmark.py"
        if (Path(REMOTE_PROJECT_DIR) / "benchmarks/benchmark.py").is_file()
        else "tests/benchmark.py"
    )
    command = [
        sys.executable,
        script,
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
    print(f"{_SEPARATOR}\nRUNNING: {' '.join(command)}\n{_SEPARATOR}")
    environment = {**os.environ, "TLA_BENCHMARK_GIT_REVISION": git_revision} if git_revision else None
    # Capture only stdout: it carries the results table, while the progress bar stays on stderr.
    process = subprocess.run(
        command, cwd=REMOTE_PROJECT_DIR, env=environment, check=False, stdout=subprocess.PIPE, text=True
    )
    print(process.stdout, end="")
    records = output.read_text() if output.exists() else ""
    print(f"{_SEPARATOR}\nEXIT CODE: {process.returncode}\n{_SEPARATOR}")
    return {
        "returncode": process.returncode,
        # Fail closed: without --allow-incomplete a zero exit always wrote records, so an empty
        # file means the run left no evidence, and a clean skip cannot pass for a measured run.
        "success": process.returncode == 0 and bool(records.strip()),
        "pytest_output": records,
        "summary": process.stdout,
        "device": device,
    }


@app.function(gpu=BENCHMARK_GPU, timeout=AB_TIMEOUT_SECONDS)
def run_revision_ab(reference: str, candidate: str, benchmark_args: str = "") -> RunResult:
    """Compare ``candidate`` with ``reference`` on one Modal GPU, in one container, with a drift repeat.

    Both revisions are cloned and run one after another by ``benchmarks/revision_ab.py``, so the ratios are a
    same-session comparison. It fails closed: a record that is not an exact, isolated measurement of its
    revision stops the run, and so does an INCOMPLETE verdict, which the script reports with a nonzero exit
    code after writing its tables. A FAIL verdict is a measured result and keeps the run successful.

    Args:
        reference: Full 40-character commit to compare against.
        candidate: Full 40-character commit under test.
        benchmark_args: Comparison options ``--process-rounds``, ``--gain-threshold``, ``--gain-presets``,
            ``--guard``, ``--median-guard``, ``--extra-candidates``, ``--presets``, ``--call`` (``assignment``
            or ``indices``), and ``--validate`` (``full`` or, for ``indices`` only, ``off``).

    Returns:
        The exit code, the success flag, every record as JSONL in ``pytest_output``, the ratio tables and
        verdicts as ``summary``, the devices the run used, and the gate failure reason when the host was
        rejected.

    Examples:
        >>> # modal run .modal/runner.py --benchmark-preset ab --ab-reference <commit>
    """
    os.chdir(REMOTE_PROJECT_DIR)
    _describe_environment()
    device = _device_label()

    gate_failure = _gpu_gate_failure(1)
    if gate_failure is not None:
        print(f"{_SEPARATOR}\nGPU GATE FAILED: {gate_failure}\n{_SEPARATOR}")
        record = json.dumps({"status": "gpu_ineligible", "details": [gate_failure]}) + "\n"
        return {
            "returncode": 1,
            "success": False,
            "gate_failure": gate_failure,
            "pytest_output": record,
            "device": device,
        }

    extra_args = shlex.split(benchmark_args)
    if any(arg.split("=", 1)[0] not in _AB_ALLOWED_ARGUMENTS for arg in extra_args if arg.startswith("--")):
        raise ValueError(f"comparison arguments may only be {', '.join(sorted(_AB_ALLOWED_ARGUMENTS))}")
    output_dir = Path(REMOTE_PROJECT_DIR) / BENCHMARK_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("benchmark-ab.jsonl", "benchmark-ab.txt"):
        (output_dir / stale).unlink(missing_ok=True)
    command = [
        sys.executable,
        "benchmarks/revision_ab.py",
        f"--reference={reference}",
        f"--candidate={candidate}",
        f"--output-dir={output_dir}",
        *extra_args,
    ]
    print(f"{_SEPARATOR}\nRUNNING: {' '.join(command)}\n{_SEPARATOR}")
    process = subprocess.run(command, cwd=REMOTE_PROJECT_DIR, check=False, stdout=subprocess.PIPE, text=True)
    print(process.stdout, end="")
    records_path, summary_path = output_dir / "benchmark-ab.jsonl", output_dir / "benchmark-ab.txt"
    records = records_path.read_text() if records_path.exists() else ""
    summary = summary_path.read_text() if summary_path.exists() else process.stdout
    print(f"{_SEPARATOR}\nEXIT CODE: {process.returncode}\n{_SEPARATOR}")
    return {
        "returncode": process.returncode,
        # Fail closed, as for one preset: an empty record file means the run left no evidence, and a
        # nonzero code covers invalid evidence, a failed pass and an INCOMPLETE verdict alike.
        "success": process.returncode == 0 and bool(records.strip()),
        "pytest_output": records,
        "summary": summary,
        "device": device,
    }


def _require_single_benchmark_gpu() -> None:
    """Refuse a benchmark unless ``MODAL_GPU`` names one type and at most one device of it.

    Modal could run a list of types on any of them. A benchmark times only the current CUDA device, so a
    device count above one, as in ``L4:2``, would only add idle GPUs and list them in the saved heading.
    """
    types = _gpu_types(_PRIMARY_GPU)
    if len(types) > 1:
        sys.exit(
            f"MODAL_GPU={_PRIMARY_GPU!r} names {len(types)} GPU types, but a benchmark needs exactly one because "
            "timings are only comparable on one type; set MODAL_GPU to a single type such as L4"
        )
    gpu_type, _, count = types[0].partition(":")
    if count.strip() not in ("", "1"):
        sys.exit(
            f"MODAL_GPU={_PRIMARY_GPU!r} requests {count.strip()} devices, but a benchmark measures one device; "
            f"set MODAL_GPU to the type alone, such as {gpu_type.strip()}"
        )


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


def _dispatch_revision_ab(reference: str, benchmark_args: str) -> None:
    """Run the revision comparison remotely and save its records and ratio tables next to the checkout.

    Args:
        reference: Full 40-character commit to compare the checked-out commit against.
        benchmark_args: Tuning for the comparison, such as ``--gain-presets wide``.
    """
    _require_single_benchmark_gpu()
    candidate = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if len(reference) != 40 or len(candidate) != 40:
        sys.exit("the A/B needs --ab-reference as a full 40-character commit and a checkout whose HEAD is a commit")
    print(
        f"{_SEPARATOR}\nGPU REVISION A/B\n{_SEPARATOR}\n"
        f"GPU request: {BENCHMARK_GPU} | reference: {reference} | candidate: {candidate}"
    )

    result = run_revision_ab.remote(reference=reference, candidate=candidate, benchmark_args=benchmark_args)

    summary = _save_benchmark_outputs(AB_PRESET, result, "The comparison printed no table; see the run log.\n")
    if not result["success"]:
        if summary is not None and result["returncode"] and not result.get("gate_failure"):
            print(f"The comparison exited with code {result['returncode']}; see the verdict lines in {summary}.")
        sys.exit(result.get("gate_failure") or result["returncode"] or "The comparison produced no records")
    print("The comparison passed its provenance and parity checks; read the verdict lines in the tables.")


def _dispatch_benchmark(preset: str, benchmark_args: str) -> None:
    """Run one benchmark preset remotely and save its JSONL and table next to the local checkout.

    Args:
        preset: One of :data:`BENCHMARK_PRESETS`.
        benchmark_args: Extra benchmark arguments, such as ``--process-rounds 5``.
    """
    if preset not in BENCHMARK_PRESETS:
        sys.exit(f"unknown preset {preset!r}; choose from {', '.join(BENCHMARK_PRESETS)}")
    _require_single_benchmark_gpu()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    print(
        f"{_SEPARATOR}\nGPU BENCHMARK\n{_SEPARATOR}\n"
        f"GPU request: {BENCHMARK_GPU} | preset: {preset} | revision: {revision}"
    )

    result = run_benchmark.remote(preset=preset, benchmark_args=benchmark_args, git_revision=revision)

    _save_benchmark_outputs(preset, result, "The benchmark printed no results table; see the run log.\n")
    if not result["success"]:
        sys.exit(result.get("gate_failure") or result["returncode"] or "Benchmark produced no records")
    print("Benchmark passed its parity and completeness gates.")


@app.local_entrypoint()
def main(
    test_path: str = "tests/",
    pytest_args: str = "-v",
    min_devices: int = 1,
    benchmark_preset: str = "",
    benchmark_args: str = "",
    ab_reference: str = "",
) -> None:
    """Dispatch the GPU run and save its log and available totals locally.

    Args:
        test_path: Path handed to pytest.
        pytest_args: Extra pytest arguments.
        min_devices: How many eligible CUDA devices the run requires.
        benchmark_preset: Run this benchmark preset instead of pytest; one of
            :data:`BENCHMARK_PRESETS`, or ``ab`` to compare revisions.
        benchmark_args: Extra benchmark arguments, such as ``--gain-presets wide`` for the ``ab`` preset.
        ab_reference: Full commit the ``ab`` preset compares the checked-out commit against.

    Examples:
        >>> # modal run .modal/runner.py --pytest-args "-v -k compiled"
        >>> # modal run .modal/runner.py --benchmark-preset rfdetr
        >>> # modal run .modal/runner.py --benchmark-preset ab --ab-reference <commit>
    """
    if benchmark_preset == AB_PRESET:
        _dispatch_revision_ab(ab_reference, benchmark_args)
        return
    if benchmark_preset:
        _dispatch_benchmark(benchmark_preset, benchmark_args)
        return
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
