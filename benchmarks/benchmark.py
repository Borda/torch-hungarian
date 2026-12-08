"""Benchmark SciPy CPU and installed CUDA backends with exact-parity gates.

The script saves lossless JSON Lines and prints a compact human-readable table.
Each requested case runs in fresh processes so cold compilation and warm latency
remain auditable without merging devices. Missing
GPU evidence, incomplete process rounds, and solver mismatches fail closed;
``--allow-incomplete`` is an explicit diagnostic-only escape hatch that never
waives a solver mismatch. Batches the public call deliberately solves on the
host (``scipy_host_routed``) are complete evidence of that call, so a run of
only such batches exits successfully, though they are never GPU evidence.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy
import torch
from scipy.optimize import linear_sum_assignment

from torch_linear_assignment import batch_linear_assignment

_SolverResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor]

_WORKER_RECORD_PREFIX = "__TLA_BENCHMARK_RECORD__="
_DEFAULT_WORKER_TIMEOUT_SECONDS = 900.0

#: Seed of every generated cost; the release A/B gate compares it between revisions.
_SEED = 320

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}

_VALIDATION_MODES = ("full", "off")

#: Named workloads as explicit ``(batch, workers, tasks)`` triples.
_PRESETS: dict[str, tuple[tuple[int, int, int], ...]] = {
    # 300 workers against three task counts. One problem is routed to SciPy by the public call,
    # so no batch is 1, which would not measure the GPU.
    "default": tuple((batch, 300, tasks) for batch in (16, 50, 208, 624) for tasks in (100, 300, 600)),
    # RF-DETR training: 300 queries per group against 1-30 targets per image. The batches are
    # 4 and 16 images x 13 query groups, and 16 images x 13 groups x 3 decoder layers.
    "rfdetr": tuple((batch, 300, tasks) for batch in (52, 208, 624) for tasks in (1, 2, 5, 10, 20, 30)),
    # Wide, square, and many-small-problem shapes, where kernel-side changes cost the most.
    "wide": ((208, 300, 300), (208, 300, 600), (208, 512, 512), (832, 300, 60)),
    # The three batch-208 orientations of the README's representative performance table, so a GPU
    # class can be added to it from one run. Run it with five process rounds, three warmup calls and
    # thirty repetitions, which the Modal lane does by default.
    "readme": ((208, 300, 100), (208, 300, 300), (208, 300, 600)),
}

#: Lowest NVIDIA compute capability the package runs Triton on; below it the public call uses SciPy.
_MINIMUM_TRITON_COMPUTE_CAPABILITY = (8, 0)

#: Implementations that solve on the GPU, the only ones whose timing a CPU/GPU speedup can describe.
_GPU_IMPLEMENTATIONS = frozenset({"triton", "legacy_cuda"})

#: The public call's deliberate SciPy route for batches too small to win on the GPU. It is recorded only
#: when Triton was usable for the input, so it is the package's own dispatch and never a fallback.
_HOST_ROUTED_IMPLEMENTATION = "scipy_host_routed"


def _csv_values(value: str) -> list[str]:
    """Split a comma-separated CLI value and reject empty selections."""
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return values


def _positive_finite_seconds(value: str) -> float:
    """Parse a positive, finite subprocess timeout in seconds."""
    try:
        seconds = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive finite number of seconds") from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number of seconds")
    return seconds


def _arguments() -> argparse.Namespace:
    """Parse the benchmark configuration and validate the selected lanes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        type=_csv_values,
        default=["scipy", "public_cuda"],
        help="comma-separated: scipy,public_cuda,public_indices,triton",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(_PRESETS),
        default="default",
        help="named (batch, workers, tasks) shapes",
    )
    parser.add_argument(
        "--dtypes",
        type=_csv_values,
        default=["float32", "float64"],
    )
    parser.add_argument(
        "--validation-modes",
        type=_csv_values,
        default=list(_VALIDATION_MODES),
        help="triton and public_indices use every requested mode; other backends use full",
    )
    parser.add_argument(
        "--label",
        help="optional label identifying the installed package or comparison run",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument(
        "--process-rounds",
        type=int,
        default=3,
        help="fresh-process repetitions; alternate rounds reverse backend order",
    )
    parser.add_argument(
        "--worker-timeout-seconds",
        type=_positive_finite_seconds,
        default=_DEFAULT_WORKER_TIMEOUT_SECONDS,
        help="maximum fresh-worker runtime in seconds; default accommodates cold GPU compilation",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="exit successfully with unavailable/OOM/skip rows for diagnostic runs only; parity failures still fail",
    )
    parser.add_argument(
        "--expect-package-version",
        help="fail unless every case reports this installed distribution version",
    )
    parser.add_argument(
        "--expect-implementation",
        choices=("triton", "legacy_cuda"),
        help="fail unless every measured non-SciPy row executes this implementation; triton also accepts"
        f" {_HOST_ROUTED_IMPLEMENTATION} rows, which the public call deliberately solves with SciPy",
    )
    parser.add_argument("--worker-case", help=argparse.SUPPRESS)
    parser.add_argument(
        "--output",
        type=Path,
        help="JSONL artifact path (default: benchmark-results-<run-id>.jsonl)",
    )
    arguments = parser.parse_args()

    unknown_backends = set(arguments.backends) - {
        "scipy",
        "public_cuda",
        "public_indices",
        "triton",
    }
    unknown_dtypes = set(arguments.dtypes) - _DTYPES.keys()
    unknown_validation_modes = set(arguments.validation_modes) - set(_VALIDATION_MODES)
    if unknown_backends:
        parser.error(f"unknown backends: {sorted(unknown_backends)}")
    if unknown_dtypes:
        parser.error(f"unknown dtypes: {sorted(unknown_dtypes)}")
    if unknown_validation_modes:
        parser.error(f"unknown validation modes: {sorted(unknown_validation_modes)}")
    if arguments.warmup < 0 or arguments.repetitions <= 0 or arguments.process_rounds <= 0:
        parser.error("repetitions/process-rounds must be positive and warmup non-negative")
    return arguments


def _versions() -> dict[str, str | None]:
    """Return package and environment versions without importing optional Triton eagerly."""
    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton_version = None
    # The active fork publishes as torch-hungarian; the frozen 0.0.x baseline is still
    # distributed upstream as torch-linear-assignment. Both install torch_linear_assignment.
    package_version = None
    for distribution_name in ("torch-hungarian", "torch-linear-assignment"):
        try:
            package_version = importlib.metadata.version(distribution_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        break
    return {
        "package": package_version,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton_version,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
    }


def _cpu_model() -> str:
    """Return the most specific locally available CPU model string."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _nvidia_smi_metadata() -> dict[str, Any]:
    """Capture best-effort driver, clock, power, and temperature state."""
    query = "driver_version,name,pci.bus_id,clocks.sm,clocks.mem,power.draw,temperature.gpu"
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
    except FileNotFoundError:
        return {"status": "unavailable", "reason": "nvidia-smi executable not found"}
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": "nvidia-smi timed out"}
    if completed.returncode != 0:
        return {
            "status": "unavailable",
            "reason": completed.stderr.strip() or f"nvidia-smi exited {completed.returncode}",
        }
    fields = ("driver_version", "name", "pci_bus_id", "sm_clock_mhz", "memory_clock_mhz", "power_w", "temperature_c")
    devices = [
        dict(zip(fields, (value.strip() for value in line.split(",")), strict=True))
        for line in completed.stdout.splitlines()
        if line.strip()
    ]
    return {"status": "measured", "devices": devices}


def _module_file(module: object) -> tuple[str | None, str | None]:
    """Return a loaded module's resolved file path and its SHA-256, each ``None`` when unavailable."""
    origin = getattr(module, "__file__", None)
    if not origin:
        return None, None
    path = Path(origin).resolve()
    return str(path), (hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)


def _source_metadata() -> dict[str, str | None]:
    """Identify the benchmark script, measured checkout, and imported package."""
    script_path = Path(__file__).resolve()
    checkout = os.environ.get("TLA_BENCHMARK_CHECKOUT")
    if checkout is None:
        git_directory = script_path.parent.parent
        # The Modal image has no .git directory, so its runner passes the revision.
        revision = os.environ.get("TLA_BENCHMARK_GIT_REVISION")
    else:
        git_directory = Path(checkout).resolve()
        revision = None
    package_origin, package_sha256 = _module_file(importlib.import_module("torch_linear_assignment"))
    assignment_origin, assignment_sha256 = _module_file(importlib.import_module("torch_linear_assignment.assignment"))
    dirty = "unavailable"
    if revision is None:
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                check=True,
                cwd=git_directory,
                text=True,
                timeout=10,
            ).stdout.strip()
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            revision = None
    try:
        dirty = (
            "dirty"
            if subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                check=True,
                cwd=git_directory,
                text=True,
                timeout=10,
            ).stdout.strip()
            else "clean"
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        pass
    return {
        "benchmark_path": str(script_path),
        "benchmark_execution_path": str(script_path),
        "benchmark_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "benchmark_git_revision": revision,
        "benchmark_git_dirty": dirty,
        "package_module_origin": package_origin,
        "package_module_sha256": package_sha256,
        "assignment_module_origin": assignment_origin,
        "assignment_module_sha256": assignment_sha256,
    }


def _run_metadata() -> dict[str, Any]:
    """Capture run-level provenance once so telemetry does not perturb every case."""
    return {
        "source": _source_metadata(),
        "system": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": _cpu_model(),
        },
        "versions": _versions(),
        "gpu_state_start": _nvidia_smi_metadata(),
    }


def _device_metadata(device: torch.device) -> dict[str, str]:
    """Describe the CPU or CUDA device that executed one benchmark record."""
    if device.type != "cuda":
        return {"type": device.type}
    properties = torch.cuda.get_device_properties(device)
    return {
        "type": "cuda",
        "name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
    }


def _backend_implementation(backend: str, cost: torch.Tensor) -> str:
    """Name the public route for the measured cost after the call loads its backend.

    A cost the public call solves with SciPy is ``scipy_host_routed`` when Triton was usable for it, so
    the package chose the host for a small batch, and ``scipy_fallback`` otherwise.
    """
    if backend not in {"public_cuda", "public_indices"}:
        return backend

    if "torch_linear_assignment._triton" in sys.modules:
        # Older releases have no shape-dependent dispatch and are still benchmarked by this script.
        assignment = sys.modules.get("torch_linear_assignment.assignment")
        uses_triton = getattr(assignment, "_uses_triton", None)
        if uses_triton is not None and not uses_triton(cost):
            # A release that cannot report Triton usability gets the fallback label, which fails closed.
            triton_usable = getattr(assignment, "_cuda_uses_triton", None)
            if triton_usable is not None and triton_usable(cost):
                return _HOST_ROUTED_IMPLEMENTATION
            return "scipy_fallback"
        return "triton"
    if "torch_linear_assignment._backend" in sys.modules:
        return "legacy_cuda"
    return "scipy_fallback"


def _implementation_metadata(implementation: str) -> dict[str, str | None]:
    """Identify and hash the loaded module that executed the GPU implementation."""
    module_name = {
        "triton": "torch_linear_assignment._triton",
        "legacy_cuda": "torch_linear_assignment._backend",
    }.get(implementation)
    origin, sha256 = _module_file(sys.modules.get(module_name) if module_name else None)
    return {"module": module_name, "origin": origin, "sha256": sha256}


def _solver_dtype_name(input_dtype: torch.dtype) -> str:
    """Name the documented dtype used by SciPy and Triton parity checks."""
    return "float64" if input_dtype == torch.float64 else "float32"


def _scipy_oracle(cost: torch.Tensor) -> torch.Tensor:
    """Solve promoted CPU costs with the public SciPy-defined semantics."""
    solver_dtype = torch.float64 if cost.dtype == torch.float64 else torch.float32
    cpu_cost = cost.detach().to(device="cpu", dtype=solver_dtype).contiguous()
    batch_size, workers, _ = cpu_cost.shape
    assignment = torch.full((batch_size, workers), -1, dtype=torch.long)
    for batch_index, matrix in enumerate(cpu_cost):
        row_indices, column_indices = linear_sum_assignment(matrix.numpy())
        assignment[batch_index, torch.from_numpy(row_indices)] = torch.from_numpy(column_indices)
    return assignment


def _backend_callable(
    backend: str,
    validation: str,
) -> Callable[[torch.Tensor], _SolverResult] | None:
    """Resolve the selected solver from the imported package."""
    if backend == "scipy":
        return _scipy_oracle
    if backend == "public_cuda":
        return batch_linear_assignment

    assignment_module = importlib.import_module("torch_linear_assignment.assignment")
    if backend == "public_indices":
        solve_indices = getattr(assignment_module, "batch_linear_assignment_indices", None)
        if solve_indices is None:
            return None
        return lambda cost: solve_indices(cost, validate=validation)

    triton_loader = getattr(assignment_module, "_load_triton_backend", None)
    if triton_loader is None:
        return None
    triton_backend = triton_loader()
    if triton_backend is None:
        return None
    return lambda cost: triton_backend.batch_linear_assignment(
        cost,
        validation=validation,
    )


def _time_call(
    operation: Callable[[torch.Tensor], _SolverResult],
    cost: torch.Tensor,
) -> tuple[float, _SolverResult]:
    """Measure one call with synchronization only at the sample boundary."""
    if cost.is_cuda:
        torch.cuda.synchronize(cost.device)
    started = time.perf_counter_ns()
    result = operation(cost)
    if cost.is_cuda:
        torch.cuda.synchronize(cost.device)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    return elapsed_ms, result


def _kernel_outputs_match(outputs: tuple[torch.Tensor, ...], *, tall: bool, expected: torch.Tensor) -> bool:
    """Compare one kernel launch's caller-oriented assignment with the oracle, keeping no reference to it."""
    return torch.equal(outputs[1 if tall else 0].to(torch.long).cpu(), expected)


def _kernel_event_timing(
    cost: torch.Tensor, implementation: str, repetitions: int, expected: torch.Tensor, *, backend: str | None = None
) -> dict[str, Any]:
    """Time the Triton solve and in-kernel validation without host readback.

    The wrapper's dtype promotion and transpose run once, outside the event window, and the launch
    uses validation ``off`` so no host read sits inside it. Rows from SciPy or the legacy CUDA
    extension have no such entry point and report ``unavailable``, which does not make a case
    incomplete. The private entry point is looked up only after the measured call has loaded it.
    """
    if backend == "public_indices":
        return {"status": "unavailable", "reason": "kernel timing does not launch with pair output"}
    solve = getattr(sys.modules.get("torch_linear_assignment._triton"), "_solve", None)
    if not cost.is_cuda or implementation != "triton" or solve is None:
        return {"status": "unavailable", "reason": f"no Triton kernel entry point for {implementation!r}"}
    _, workers, tasks = cost.shape
    if cost.numel() == 0:
        return {"status": "unavailable", "reason": "empty problems launch no kernel"}
    tall = tasks < workers
    solver_cost = cost if cost.dtype == torch.float64 else cost.to(torch.float32)
    solver_cost = (solver_cost.transpose(1, 2) if tall else solver_cost).contiguous()
    samples = []
    with torch.cuda.device(cost.device):
        # One untimed launch so no lazy setup can land inside the first event window.
        outputs = solve(solver_cost, "off")
        matched = _kernel_outputs_match(outputs, tall=tall, expected=expected)
        # The outputs are views of the launch's whole workspace. Dropping them outside the event
        # window lets the next launch allocate its own without holding two workspaces at once.
        del outputs
        if not matched:
            return {"status": "parity_failed", "result_call": "kernel_warmup"}
        for _ in range(repetitions):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(cost.device)
            start.record()
            outputs = solve(solver_cost, "off")
            end.record()
            end.synchronize()
            matched = _kernel_outputs_match(outputs, tall=tall, expected=expected)
            del outputs
            if not matched:
                return {"status": "parity_failed", "result_call": f"kernel_timed:{len(samples)}"}
            samples.append(start.elapsed_time(end))
    return {
        "status": "measured",
        "n": repetitions,
        "median": statistics.median(samples),
        "p95": _nearest_rank_p95(samples),
        "samples": samples,
        "quantile": "nearest_rank",
        "timer": "cuda_events",
        # The device idles until the host launches, so launch overhead lands inside the window.
        "included": [
            "solver workspace allocation",
            "Triton launch host overhead",
            "kernel execution",
            "in-kernel validation",
        ],
        "excluded": [
            "host validation readback and error reporting",
            "dtype promotion",
            "transpose",
            "result conversion",
        ],
    }


def _nearest_rank_p95(samples: list[float]) -> float:
    """Return the deterministic nearest-rank 95th percentile."""
    ordered = sorted(samples)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _output_contract(
    *,
    actual: torch.Tensor,
    expected: torch.Tensor,
    expected_device: torch.device,
    tasks: int,
) -> tuple[torch.Tensor, list[str]]:
    """Validate assignment shape, dtype, device, and task-index range for diagnostics."""
    cpu_actual = actual.detach().cpu()
    violations = []
    if actual.shape != expected.shape:
        violations.append("shape")
    if actual.dtype != torch.long:
        violations.append("dtype")
    if actual.device != expected_device:
        violations.append("device")
    if ((cpu_actual < -1) | (cpu_actual >= tasks)).any():
        violations.append("assignment_range")
    return cpu_actual, violations


def _pair_output_contract(
    actual: _SolverResult, shape: torch.Size, device: torch.device
) -> tuple[torch.Tensor | None, list[str]]:
    """Validate public pairs before scattering them into a CPU assignment map."""
    batch, workers, tasks = shape
    expected = {"shape": [batch, min(workers, tasks)], "dtype": str(torch.long), "device": str(device)}
    if not isinstance(actual, tuple) or len(actual) != 2 or not all(isinstance(part, torch.Tensor) for part in actual):
        return None, ["pair_output"]

    violations = []
    for name, tensor in zip(("rows", "cols"), actual):
        observed = {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device)}
        violations.extend(f"{name}_{field}" for field, value in observed.items() if value != expected[field])
    if violations:
        return None, violations

    # Check values on the host so parity allocates no CUDA memory between timed calls.
    rows, cols = (part.detach().cpu() for part in actual)
    if ((rows < 0) | (rows >= workers)).any():
        violations.append("rows_range")
    if ((cols < 0) | (cols >= tasks)).any():
        violations.append("cols_range")
    if (rows[:, 1:] <= rows[:, :-1]).any():
        violations.append("rows_order")
    if violations:
        return None, violations

    assignment = torch.full((batch, workers), -1, dtype=torch.long, device="cpu")
    assignment.scatter_(1, rows, cols)
    return assignment, violations


def _parity_diagnostics(
    *,
    cost: torch.Tensor,
    expected: torch.Tensor,
    actual: _SolverResult,
    result_call: str,
    expected_device: torch.device,
    pair_output: bool = False,
) -> dict[str, Any] | None:
    """Describe an exact-parity failure: the call, the input digest, and the broken contract or batches."""
    if pair_output:
        cpu_actual, contract_violations = _pair_output_contract(actual, cost.shape, expected_device)
    else:
        cpu_actual, contract_violations = _output_contract(
            actual=cast(torch.Tensor, actual),
            expected=expected,
            expected_device=expected_device,
            tasks=cost.shape[2],
        )
    input_bytes = cost.contiguous().view(torch.uint8).numpy().tobytes()
    diagnostics = {
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "result_call": result_call,
        "contract_violations": contract_violations,
    }
    if contract_violations:
        return diagnostics

    assert cpu_actual is not None
    mismatched_indices = (cpu_actual != expected).any(dim=1).nonzero().flatten().tolist()
    if not mismatched_indices:
        return None
    return {**diagnostics, "mismatched_batch_indices": mismatched_indices}


def _mismatch_record(base: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Build the non-eligible case record of a solver result that differs from the oracle."""
    return {
        **base,
        "status": "parity_failed",
        "parity": {"oracle": "scipy_promoted", "exact": False},
        "diagnostics": diagnostics,
        "acceptance_eligible": False,
    }


def _parity_failure_record(
    *,
    base: dict[str, Any],
    cost: torch.Tensor,
    expected: torch.Tensor,
    actual: _SolverResult,
    result_call: str,
    expected_device: torch.device,
) -> dict[str, Any] | None:
    """Build a non-eligible case record when one solver invocation diverges."""
    diagnostics = _parity_diagnostics(
        cost=cost,
        expected=expected,
        actual=actual,
        result_call=result_call,
        expected_device=expected_device,
        pair_output=base.get("backend") == "public_indices",
    )
    return None if diagnostics is None else _mismatch_record(base, diagnostics)


def _output_path(requested: Path | None, run_id: str) -> Path:
    """Resolve the explicit artifact path or a run-specific default."""
    return requested if requested is not None else Path(f"benchmark-results-{run_id}.jsonl")


def _emit(record: dict[str, Any], output: Path) -> None:
    """Append one lossless record to the JSONL artifact."""
    line = json.dumps(record, sort_keys=True)
    with output.open("a", encoding="utf-8") as output_file:
        output_file.write(f"{line}\n")


#: Console table columns, in order.
_TABLE_COLUMNS = (
    "run",
    "backend",
    "validation",
    "dtype",
    "batch",
    "workers x tasks",
    "status",
    "warm median ms",
    "warm p95 ms",
    "solver median ms",
    "cold ms",
    "CPU/GPU warm",
    "exact parity",
    "rounds",
)


def _format_table(rows: list[dict[str, str]]) -> str:
    """Format rows of cells keyed by column, with ``-`` in every column a row leaves out."""
    table = [[row.get(column, "-") for column in _TABLE_COLUMNS] for row in rows]
    return pd.DataFrame(table, columns=list(_TABLE_COLUMNS)).to_string(index=False, justify="left")


def _identity_cells(record: dict[str, Any]) -> dict[str, str]:
    """Return the cells naming one record's run, lane, validation mode, dtype, shape and status."""
    shape = record.get("shape", {})
    return {
        "run": str(record.get("run_label") or record.get("versions", {}).get("package") or "-"),
        "backend": _backend_label(record),
        "validation": str(record.get("validation_mode", "-")),
        "dtype": str(record.get("input_dtype", "-")),
        "batch": str(shape.get("batch", "-")),
        "workers x tasks": f"{shape['workers']} x {shape['tasks']}" if "workers" in shape and "tasks" in shape else "-",
        "status": str(record["status"]),
    }


def _case_cells(group: list[dict[str, Any]], scipy_warm: dict[str, float]) -> dict[str, str]:
    """Return one case's cells: medians across its fresh-process rounds, the worst round's p95, and parity.

    Parity reads ``yes`` only when every required round was measured. The CPU/GPU speedup also needs a
    GPU implementation and a complete SciPy case on the same input, whose warm median ``scipy_warm``
    holds under the input digest.
    """
    first = group[0]
    rounds = first["process_statistics"]
    complete = rounds["status"] == "measured"
    warm = rounds["warm_median_ms"]["median"]
    kernel = [
        record["timing"]["kernel_ms"]["median"] for record in group if "median" in record["timing"].get("kernel_ms", {})
    ]
    gpu_complete = complete and first.get("implementation") in _GPU_IMPLEMENTATIONS
    cpu_warm = scipy_warm.get(rounds["input_sha256"]) if gpu_complete else None
    return {
        **_identity_cells(first),
        "warm median ms": f"{warm:.1f}",
        "warm p95 ms": f"{max(record['timing']['warm_ms']['p95'] for record in group):.1f}",
        "solver median ms": f"{statistics.median(kernel):.2f}" if kernel else "-",
        "cold ms": f"{rounds['cold_first_call_ms']['median']:.1f}",
        "CPU/GPU warm": f"{cpu_warm / warm:.1f}x" if cpu_warm is not None else "-",
        "exact parity": "yes" if complete else "-",
        "rounds": str(len(group)),
    }


def _backend_label(record: dict[str, Any]) -> str:
    """Name the measured lane, and the implementation it ran when that differs from the lane.

    The public call and the private Triton lane both execute Triton on a supported GPU, so the
    label keeps them apart as ``public_cuda/triton`` and ``triton``.
    """
    backend = record.get("backend")
    implementation = record.get("implementation")
    if backend is None or implementation in (None, backend):
        return str(implementation or backend or "-")
    return f"{backend}/{implementation}"


def _print_summary(records: list[dict[str, Any]], output: Path) -> None:
    """Print one row per measured case and per other record, limitations, and the complete JSONL location.

    Measured records must carry their process statistics.
    """
    groups = _case_rounds(records)
    scipy_warm: dict[str, float] = {}
    for group in groups:
        rounds = group[0]["process_statistics"]
        if group[0]["backend"] == "scipy" and rounds["status"] == "measured":
            scipy_warm[rounds["input_sha256"]] = rounds["warm_median_ms"]["median"]
    rows = [_case_cells(group, scipy_warm) for group in groups]
    rows += [
        {**_identity_cells(record), "exact parity": "no" if record.get("parity", {}).get("exact") is False else "-"}
        for record in records
        if record.get("status") != "measured"
    ]
    print(_format_table(rows))
    limitations = [detail for record in records for detail in record.get("details", [])]
    if limitations:
        print("\nLimitations:\n" + "\n".join(f"- {detail}" for detail in limitations))
    print(f"\nJSONL results: {output.resolve()}", flush=True)


def _status_record(
    status: str,
    run_id: str,
    run_label: str | None = None,
) -> dict[str, Any]:
    """Build a non-measurement record with explicit acceptance exclusion."""
    return {
        "schema_version": 1,
        "record_type": "run",
        "status": status,
        "run_id": run_id,
        "run_label": run_label,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "versions": _versions(),
        "acceptance_eligible": False,
    }


def _cold_definition(backend: str) -> str:
    """Name what the first timed call of a fresh worker covers for one backend."""
    if backend == "scipy":
        return "fresh_process_first_scipy_solver_call_after_package_import_and_input_setup"
    return "fresh_process_first_public_solver_call_after_package_import_cuda_context_and_device_input_setup"


def _case_rounds(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group measured records into the fresh-process rounds of each case and input."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in records:
        shape = record.get("shape", {})
        required_shape = ("batch", "workers", "tasks")
        if record.get("status") != "measured" or any(name not in shape for name in required_shape):
            continue
        key = (
            record.get("backend"),
            record.get("implementation"),
            record.get("validation_mode"),
            shape["batch"],
            shape["workers"],
            shape["tasks"],
            record.get("input_dtype"),
            record.get("seed"),
            record.get("input_sha256"),
        )
        groups.setdefault(key, []).append(record)
    return list(groups.values())


def _attach_process_statistics(records: list[dict[str, Any]], required_rounds: int) -> None:
    """Aggregate cold and warm timing across the required fresh-process rounds."""
    for group in _case_rounds(records):
        rounds = sorted(record["process_round"] for record in group)
        input_hashes = {record.get("input_sha256") for record in group}
        cold_samples = [record["timing"]["cold_first_call_ms"] for record in group]
        warm_samples = [record["timing"]["warm_ms"]["median"] for record in group]
        isolated = all(record.get("process_isolated", False) for record in group)
        complete = rounds == list(range(required_rounds)) and len(input_hashes) == 1 and isolated
        process_statistics = {
            "status": "measured" if complete else "incomplete",
            "rounds": rounds,
            "required_rounds": required_rounds,
            "input_sha256": next(iter(input_hashes)) if len(input_hashes) == 1 else None,
            "cold_first_call_ms": {
                "samples": cold_samples,
                "median": statistics.median(cold_samples),
                "p95": _nearest_rank_p95(cold_samples),
            },
            "warm_median_ms": {
                "samples": warm_samples,
                "median": statistics.median(warm_samples),
                "p95": _nearest_rank_p95(warm_samples),
            },
        }
        cold_compilation = {
            "status": process_statistics["status"],
            "definition": _cold_definition(group[0]["backend"]),
            "samples_required": required_rounds,
            "n": len(cold_samples),
            "samples_ms": cold_samples,
            "median_ms": statistics.median(cold_samples),
            "p95_ms": _nearest_rank_p95(cold_samples),
            "quantile": "nearest_rank",
            "fresh_process": isolated,
            # Every fresh worker gets its own empty Triton cache, so its first call compiles the kernel.
            "cache_policy": (
                "empty_unique_triton_cache" if group[0].get("implementation") == "triton" else "not_applicable"
            ),
        }
        for record in group:
            record["process_statistics"] = process_statistics
            record["cold_compilation"] = cold_compilation
            if not complete:
                record["acceptance_eligible"] = False


def _case_record(
    *,
    run_id: str,
    backend: str,
    validation: str,
    batch: int,
    workers: int,
    tasks: int,
    dtype_name: str,
    seed: int,
    warmup: int,
    repetitions: int,
    run_label: str | None = None,
    process_round: int = 0,
    process_isolated: bool = False,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure one backend/workload pair and validate every solver result."""
    dtype = _DTYPES[dtype_name]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cpu_cost = torch.randn((batch, workers, tasks), generator=generator, dtype=dtype)
    operation = _backend_callable(backend, validation)
    benchmark_cost = cpu_cost if backend == "scipy" else cpu_cost.cuda()
    included_work = [
        "backend adapter invocation",
        "solver workspace allocation",
        "solver execution",
        "result construction and conversion",
    ]
    excluded_work = [
        "benchmark and backend imports",
        "input generation",
        "SciPy oracle construction",
        "post-timing parity diagnostics",
    ]
    if benchmark_cost.is_cuda:
        included_work.append("CUDA completion synchronization")
        excluded_work.extend(["CUDA context creation", "host-to-device input transfer"])
    base = {
        "schema_version": 1,
        "record_type": "case",
        "run_id": run_id,
        "run_label": run_label,
        "process_round": process_round,
        "process_isolated": process_isolated,
        "backend": backend,
        "validation_mode": validation,
        "device": _device_metadata(benchmark_cost.device),
        "versions": _versions(),
        "run_metadata": run_metadata,
        "shape": {
            "batch": batch,
            "workers": workers,
            "tasks": tasks,
            "orientation": ("transpose" if tasks < workers else "square" if tasks == workers else "direct"),
        },
        "input_dtype": dtype_name,
        "solver_dtype": _solver_dtype_name(dtype),
        "seed": seed,
        "input_sha256": hashlib.sha256(memoryview(cpu_cost.contiguous().view(torch.uint8).numpy())).hexdigest(),
        "measurement_scope": {
            "kind": "cpu_solver_latency" if backend == "scipy" else "device_resident_solver_latency",
            "included": included_work,
            "excluded": excluded_work,
        },
    }
    if operation is None:
        implementation = _backend_implementation(backend, benchmark_cost)
        return {
            **base,
            "implementation": implementation,
            "implementation_source": _implementation_metadata(implementation),
            "status": "backend_unavailable",
            "acceptance_eligible": False,
        }

    cold_ms, result = _time_call(operation, benchmark_cost)
    implementation = _backend_implementation(backend, benchmark_cost)
    base["implementation"] = implementation
    base["implementation_source"] = _implementation_metadata(implementation)
    if implementation == "triton":
        included_work.append("in-kernel validation")
        if validation != "off":
            included_work.append("checked-mode validation outside the kernel")

    # Construct the oracle only after the first timed public solver call. This
    # preserves a symmetric first-call boundary while still rejecting its result.
    oracle = _scipy_oracle(cpu_cost)

    def check(result: _SolverResult, result_call: str) -> dict[str, Any] | None:
        """Return the parity-failure record of one solver result, or ``None`` when it matches the oracle."""
        return _parity_failure_record(
            base=base,
            cost=cpu_cost,
            expected=oracle,
            actual=result,
            result_call=result_call,
            expected_device=benchmark_cost.device,
        )

    if (failure := check(result, "cold")) is not None:
        return failure
    for index in range(warmup):
        result = operation(benchmark_cost)
        if (failure := check(result, f"warmup:{index}")) is not None:
            return failure

    # Release each output before the next timed call, so no timed call runs while one is held.
    del result
    samples = []
    for index in range(repetitions):
        elapsed_ms, result = _time_call(operation, benchmark_cost)
        if (failure := check(result, f"timed:{index}")) is not None:
            return failure
        samples.append(elapsed_ms)
        del result
    kernel_timing = _kernel_event_timing(benchmark_cost, implementation, repetitions, oracle, backend=backend)
    if kernel_timing.get("status") == "parity_failed":
        return _mismatch_record(base, kernel_timing)
    return {
        **base,
        "status": "measured",
        "timing": {
            "cold_first_call_ms": cold_ms,
            "cold_method": _cold_definition(backend),
            "warm_ms": {
                "n": repetitions,
                "warmup": warmup,
                "median": statistics.median(samples),
                "p95": _nearest_rank_p95(samples),
                "samples": samples,
                "quantile": "nearest_rank",
                "timer": "wall_clock_plus_cuda_sync",
            },
            "kernel_ms": kernel_timing,
        },
        "parity": {"oracle": "scipy_promoted", "exact": True},
        "acceptance_eligible": (
            backend in {"public_cuda", "public_indices", "triton"} and implementation in _GPU_IMPLEMENTATIONS
        ),
    }


def _validation_modes(backend: str, requested: Iterable[str]) -> list[str]:
    """Return the requested validation modes supported by the selected lane."""
    return list(requested) if backend in {"triton", "public_indices"} else ["full"]


def _case_matrix(arguments: argparse.Namespace) -> list[tuple[int, str, str, int, int, int, str]]:
    """Interleave comparable backends and reverse their order on every other process round."""
    cases = []
    for process_round in range(arguments.process_rounds):
        backends = list(arguments.backends)
        if process_round % 2:
            backends.reverse()
        for batch, workers, tasks in _PRESETS[arguments.preset]:
            for dtype_name in arguments.dtypes:
                for backend in backends:
                    for validation in _validation_modes(backend, arguments.validation_modes):
                        cases.append((process_round, backend, validation, batch, workers, tasks, dtype_name))
    return cases


def _case_status_record(specification: dict[str, Any], status: str, detail: str | None = None) -> dict[str, Any]:
    """Build an auditable non-measurement row for one requested case."""
    record = {
        **_status_record(status, specification["run_id"], specification.get("run_label")),
        "record_type": "case",
        "process_round": specification.get("process_round", 0),
        "backend": specification["backend"],
        "validation_mode": specification["validation"],
        "shape": {
            "batch": specification["batch"],
            "workers": specification["workers"],
            "tasks": specification["tasks"],
        },
        "input_dtype": specification["dtype_name"],
        "seed": specification["seed"],
        "run_metadata": specification.get("run_metadata"),
    }
    if detail:
        record["detail"] = detail
    return record


def _worker_case_record(specification: dict[str, Any]) -> dict[str, Any]:
    """Execute one isolated case while converting expected memory failures to evidence."""
    run_metadata = specification.get("run_metadata")
    if run_metadata is not None:
        specification = {
            **specification,
            "run_metadata": {**run_metadata, "source": _source_metadata()},
        }
    try:
        return _case_record(**specification)
    except (torch.OutOfMemoryError, MemoryError) as error:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _case_status_record(specification, "oom", str(error))


def _read_worker_record(completed: subprocess.CompletedProcess[str]) -> dict[str, Any] | None:
    """Decode the last case record only after a successful worker exit."""
    if completed.returncode != 0:
        return None
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(_WORKER_RECORD_PREFIX):
            try:
                record = json.loads(line.removeprefix(_WORKER_RECORD_PREFIX))
            except json.JSONDecodeError:
                return None
            if isinstance(record, dict) and isinstance(record.get("status"), str) and record["status"]:
                return record
            return None
    return None


def _isolated_case_record(specification: dict[str, Any]) -> dict[str, Any]:
    """Run one backend/case in a fresh interpreter and recover its JSON record."""
    worker_timeout_seconds = specification.get("worker_timeout_seconds", _DEFAULT_WORKER_TIMEOUT_SECONDS)
    worker_specification = {
        **{key: value for key, value in specification.items() if key != "worker_timeout_seconds"},
        "process_isolated": True,
    }
    command = [sys.executable, str(Path(__file__).resolve()), "--worker-case", json.dumps(worker_specification)]
    try:
        # An empty Triton cache per worker, so its first call compiles the kernel.
        with tempfile.TemporaryDirectory(prefix="tla-triton-cache-") as cache_directory:
            environment = os.environ.copy()
            environment["TRITON_CACHE_DIR"] = cache_directory
            completed = subprocess.run(
                command,
                capture_output=True,
                check=False,
                env=environment,
                text=True,
                timeout=worker_timeout_seconds,
            )
    except subprocess.TimeoutExpired:
        record = _case_status_record(
            specification,
            "worker_timeout",
            f"worker exceeded configured {worker_timeout_seconds:g}-second timeout",
        )
        record["worker_timeout_seconds"] = worker_timeout_seconds
        return record
    record = _read_worker_record(completed)
    if record is not None:
        return record
    detail = completed.stderr.strip() or completed.stdout.strip() or f"worker exited {completed.returncode}"
    return _case_status_record(specification, "worker_failed", detail[-4000:])


def _identity_failures(records: list[dict[str, Any]], arguments: argparse.Namespace) -> list[str]:
    """Return explicit package or backend identity expectation failures.

    A Triton expectation covers the rows the public call sends to the GPU. Rows it deliberately solves
    on the host, recorded as ``scipy_host_routed``, satisfy it, including a run made only of them.
    """
    failures = []
    expected_package = getattr(arguments, "expect_package_version", None)
    if expected_package:
        observed = sorted(
            {record.get("versions", {}).get("package") for record in records if record.get("record_type") == "case"},
            key=str,
        )
        if observed != [expected_package]:
            failures.append(f"expected package {expected_package}, observed {observed}")
    expected_implementation = getattr(arguments, "expect_implementation", None)
    if expected_implementation:
        measured = [
            record for record in records if record.get("backend") != "scipy" and record.get("status") == "measured"
        ]
        host_route_allowed = expected_implementation == "triton"
        observed = sorted(
            {
                record.get("implementation")
                for record in measured
                if not (host_route_allowed and record.get("implementation") == _HOST_ROUTED_IMPLEMENTATION)
            },
            key=str,
        )
        only_host_routed = host_route_allowed and bool(measured) and not observed
        if observed != [expected_implementation] and not only_host_routed:
            failures.append(f"expected implementation {expected_implementation}, observed {observed}")
    return failures


def _case_is_complete(record: dict[str, Any]) -> bool:
    """Return whether a requested case produced publishable measurement evidence.

    The public call's deliberate host route for a small batch is complete evidence of that call,
    though it is never GPU acceptance evidence; the SciPy fallback is not complete.
    """
    if record.get("status") != "measured":
        return False
    process_statistics = record.get("process_statistics")
    if process_statistics is not None and process_statistics.get("status") != "measured":
        return False
    return (
        record.get("backend") == "scipy"
        or record.get("implementation") == _HOST_ROUTED_IMPLEMENTATION
        or record.get("acceptance_eligible") is True
    )


def _triton_ineligibility(arguments: argparse.Namespace) -> str | None:
    """Explain why the current CUDA device cannot give Triton evidence, or return ``None``.

    Only a run that measures the Triton backend or expects the public call to use it is
    affected; a ``public_cuda``-only run still measures a legacy build or the SciPy fallback.
    """
    wants_triton = "triton" in getattr(arguments, "backends", ()) or (
        getattr(arguments, "expect_implementation", None) == "triton"
    )
    if not wants_triton:
        return None
    device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_index)
    if capability >= _MINIMUM_TRITON_COMPUTE_CAPABILITY:
        return None
    minimum = ".".join(map(str, _MINIMUM_TRITON_COMPUTE_CAPABILITY))
    return (
        f"{torch.cuda.get_device_name(device_index)} (cuda:{device_index}) has compute capability "
        f"{capability[0]}.{capability[1]}; the Triton backend requires {minimum} or newer, "
        "so the GPU cases were skipped"
    )


def _skip_run(
    status: str,
    details: list[str],
    run_id: str,
    arguments: argparse.Namespace,
    output: Path,
    run_metadata: dict[str, Any],
) -> None:
    """Record why no case ran, and fail closed unless the run is an explicit diagnostic."""
    record = _status_record(status, run_id, getattr(arguments, "label", None))
    if details:
        record["details"] = details
    record["run_metadata"] = {**run_metadata, "gpu_state_end": _nvidia_smi_metadata()}
    _emit(record, output)
    _print_summary([record], output)
    if not getattr(arguments, "allow_incomplete", False):
        raise SystemExit(1)


def _benchmark_progress(
    cases: list[tuple[int, str, str, int, int, int, str]],
) -> Iterable[tuple[int, str, str, int, int, int, str]]:
    """Yield cases and log up to twenty completed-case count lines."""
    total = len(cases)
    interval = max(1, (total + 19) // 20)
    for completed, case in enumerate(cases, start=1):
        yield case
        if completed % interval == 0 or completed == total:
            print(f"Benchmark cases: {completed}/{total}", file=sys.stderr, flush=True)


def main() -> None:
    """Run the configured matrix and emit the requested output.

    Examples:
        Compare SciPy with the public call on the wide workload::

            python benchmarks/benchmark.py --preset wide --backends scipy,public_cuda
    """
    arguments = _arguments()
    worker_case = getattr(arguments, "worker_case", None)
    if worker_case:
        record = _worker_case_record(json.loads(worker_case))
        print(f"{_WORKER_RECORD_PREFIX}{json.dumps(record, sort_keys=True)}", flush=True)
        return

    run_id = time.strftime("%Y-%m-%dT%H-%M-%SZ", time.gmtime())
    output = _output_path(arguments.output, run_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    records: list[dict[str, Any]] = []
    run_metadata = _run_metadata()
    requires_cuda = any(backend != "scipy" for backend in getattr(arguments, "backends", ("public_cuda",)))
    if requires_cuda and not torch.cuda.is_available():
        _skip_run("gpu_skipped", [], run_id, arguments, output, run_metadata)
        return
    ineligibility = _triton_ineligibility(arguments) if requires_cuda else None
    if ineligibility is not None:
        _skip_run("gpu_ineligible", [ineligibility], run_id, arguments, output, run_metadata)
        return

    cases = _case_matrix(arguments)
    for process_round, backend, validation, batch, workers, tasks, dtype_name in _benchmark_progress(cases):
        specification = {
            "run_id": run_id,
            "backend": backend,
            "validation": validation,
            "batch": batch,
            "workers": workers,
            "tasks": tasks,
            "dtype_name": dtype_name,
            "seed": _SEED,
            "warmup": arguments.warmup,
            "repetitions": arguments.repetitions,
            "run_label": getattr(arguments, "label", None),
            "process_round": process_round,
            "run_metadata": run_metadata,
            "worker_timeout_seconds": getattr(arguments, "worker_timeout_seconds", _DEFAULT_WORKER_TIMEOUT_SECONDS),
        }
        record = _isolated_case_record(specification)
        records.append(record)

    gpu_state_end = _nvidia_smi_metadata()
    for record in records:
        record.setdefault("run_metadata", run_metadata)["gpu_state_end"] = gpu_state_end
    _attach_process_statistics(records, arguments.process_rounds)
    case_records = list(records)
    incomplete = any(not _case_is_complete(record) for record in case_records)
    parity_failures = sum(record.get("status") == "parity_failed" for record in case_records)
    if arguments.allow_incomplete:
        for record in case_records:
            record["acceptance_eligible"] = False
            record["acceptance_exclusion"] = "diagnostic_allow_incomplete"
    identity_failures = _identity_failures(records, arguments)
    if identity_failures:
        records.append(
            {
                **_status_record("identity_failed", run_id, getattr(arguments, "label", None)),
                "details": identity_failures,
                "run_metadata": {**run_metadata, "gpu_state_end": gpu_state_end},
            }
        )
    for record in records:
        _emit(record, output)
    _print_summary(records, output)
    if parity_failures:
        # A wrong assignment is a correctness failure, never missing evidence, so no option waives it.
        print(
            f"Exact parity failed in {parity_failures} case(s); --allow-incomplete does not waive parity failures.",
            file=sys.stderr,
            flush=True,
        )
    if parity_failures or identity_failures or (incomplete and not getattr(arguments, "allow_incomplete", False)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
