"""Regression tests for benchmark correctness gates and replay diagnostics."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

import torch_linear_assignment.assignment as assignment_module


def _load_benchmark_module(module_name: str = "torch_linear_assignment_benchmark") -> ModuleType:
    """Load the standalone benchmark script by path; it is a CLI, not an importable test module."""
    path = Path(__file__).parents[1] / "benchmark.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark_module()


def test_benchmark_import_requires_only_public_package_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent the copied benchmark from requiring implementation-private helpers on PyPI 0.0.6."""
    import torch_linear_assignment.assignment as assignment_module

    for name in (
        "_load_triton_backend",
        "batch_linear_assignment_cpu",
        "batch_linear_assignment_indices",
    ):
        monkeypatch.delattr(assignment_module, name, raising=False)

    module = _load_benchmark_module("torch_linear_assignment_benchmark_public_only")

    assert callable(module.batch_linear_assignment)
    assert callable(module._scipy_oracle)


def test_default_backends_compare_scipy_cpu_and_public_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent default evidence from benchmarking only private implementation variants."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py"])

    arguments = benchmark._arguments()

    assert arguments.backends == ["scipy", "public_cuda"]
    assert arguments.seed == 320
    assert arguments.process_rounds == 3
    assert arguments.worker_timeout_seconds == 900.0
    assert arguments.backend_order == "alternate"
    assert arguments.allow_incomplete is False


def test_arguments_preserve_an_optional_package_run_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent copied-package benchmark evidence from losing its user-provided identity."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--label", "pypi-0.0.6"])

    arguments = benchmark._arguments()

    assert arguments.label == "pypi-0.0.6"


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        pytest.param("public_indices", ["off", "full"], id="public-pair-modes"),
        pytest.param("triton", ["off", "nonfinite_only", "full"], id="private-triton-modes"),
        pytest.param("scipy", ["full"], id="scipy-full"),
        pytest.param("public_cuda", ["full"], id="public-cuda-full"),
    ],
)
def test_backend_selects_supported_validation_modes(
    monkeypatch: pytest.MonkeyPatch, backend: str, expected: list[str]
) -> None:
    """Keep requested validation modes in order for each selected backend."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--backends", backend, "--validation-modes", "off,nonfinite_only,full"],
    )

    arguments = benchmark._arguments()

    assert benchmark._validation_modes(backend, arguments.validation_modes) == expected


def test_arguments_reject_public_indices_without_supported_validation_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject configurations that would silently omit the public pairs lane."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--backends", "triton,public_indices", "--validation-modes", "infeasibility_flag_only"],
    )

    with pytest.raises(SystemExit, match="2"):
        benchmark._arguments()

    assert "public_indices requires --validation-modes to include full or off" in capsys.readouterr().err


def test_cpu_device_metadata_and_versions_identify_the_installed_package() -> None:
    """Prevent SciPy rows from claiming CUDA or hiding the package version under test."""
    assert benchmark._device_metadata(torch.device("cpu")) == {"type": "cpu"}
    assert "package" in benchmark._versions()


def test_source_metadata_hashes_benchmark_and_imported_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent development artifacts from losing dispatch and dirty-worktree identity."""

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        """Return independent revision and tracked-worktree evidence."""
        if command == ["git", "rev-parse", "HEAD"]:
            return SimpleNamespace(stdout="abc123\n")
        assert command == ["git", "status", "--porcelain"]
        return SimpleNamespace(stdout=" M src/torch_linear_assignment/assignment.py\n")

    monkeypatch.setattr(benchmark.subprocess, "run", run)

    source = benchmark._source_metadata()

    assert source["benchmark_git_revision"] == "abc123"
    assert source["benchmark_git_dirty"] == "dirty"
    assert len(source["benchmark_sha256"]) == 64
    assert source["package_module_origin"]
    assert len(source["package_module_sha256"]) == 64
    assignment_path = Path(benchmark.importlib.import_module("torch_linear_assignment.assignment").__file__).resolve()
    assert source["assignment_module_origin"] == str(assignment_path)
    assert source["assignment_module_sha256"] == hashlib.sha256(assignment_path.read_bytes()).hexdigest()
    assert source["assignment_module_sha256"] != source["package_module_sha256"]


def test_source_metadata_accepts_original_path_and_revision_from_copied_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent import-isolated benchmark copies from losing repository provenance."""
    original = Path(benchmark.__file__).with_name("benchmark.py").resolve()
    monkeypatch.setenv("TLA_BENCHMARK_SOURCE_PATH", str(original))
    monkeypatch.setenv("TLA_BENCHMARK_GIT_REVISION", "copied-run-revision")
    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda command, **_kwargs: (
            SimpleNamespace(stdout="")
            if command == ["git", "status", "--porcelain"]
            else pytest.fail("environment revision must avoid a second git revision subprocess")
        ),
    )

    source = benchmark._source_metadata()

    assert source["benchmark_path"] == str(original)
    assert source["benchmark_git_revision"] == "copied-run-revision"
    assert source["benchmark_git_dirty"] == "clean"


def test_source_metadata_reads_git_from_measured_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the benchmark script hash separate from the measured checkout's Git identity."""
    script = Path(benchmark.__file__).resolve()
    monkeypatch.setenv("TLA_BENCHMARK_CHECKOUT", str(tmp_path))
    monkeypatch.setenv("TLA_BENCHMARK_SOURCE_PATH", str(tmp_path / "benchmark.py"))
    monkeypatch.setenv("TLA_BENCHMARK_GIT_REVISION", "runner-revision")

    def run(command: list[str], *, cwd: Path, **_kwargs: object) -> SimpleNamespace:
        """Return Git evidence only for the measured checkout."""
        assert cwd == tmp_path.resolve()
        return SimpleNamespace(
            stdout={
                ("git", "rev-parse", "HEAD"): "measured-revision\n",
                ("git", "status", "--porcelain"): " M src/torch_linear_assignment/assignment.py\n",
            }[tuple(command)]
        )

    monkeypatch.setattr(benchmark.subprocess, "run", run)

    source = benchmark._source_metadata()

    assert source["benchmark_git_revision"] == "measured-revision"
    assert source["benchmark_git_dirty"] == "dirty"
    assert source["benchmark_path"] == str(script)
    assert source["benchmark_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_arguments_reject_non_positive_or_non_finite_worker_timeouts(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    """Prevent an unbounded worker subprocess from becoming a stuck benchmark run."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--worker-timeout-seconds", value])

    with pytest.raises(SystemExit, match="2"):
        benchmark._arguments()


def test_public_cuda_backend_uses_the_installed_public_callable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent the portable CUDA lane from silently selecting a current private backend."""
    expected = torch.tensor([[1, 0]], dtype=torch.long)
    calls: list[torch.Tensor] = []

    def public_solver(cost: torch.Tensor) -> torch.Tensor:
        """Record the tensor routed through the public CUDA adapter."""
        calls.append(cost)
        return expected

    monkeypatch.setattr(benchmark, "batch_linear_assignment", public_solver)
    operation = benchmark._backend_callable("public_cuda", "full")
    cost = torch.tensor([[[4.0, 1.0], [2.0, 3.0]]])

    assert operation is not None
    assert torch.equal(operation(cost), expected)
    assert calls == [cost]


@pytest.mark.parametrize("validation", ["full", "off"])
def test_public_indices_callable_passes_validate(monkeypatch: pytest.MonkeyPatch, validation: str) -> None:
    """Forward the selected mode by the public API's keyword."""
    cost = torch.tensor([[[4.0, 1.0], [2.0, 3.0]]])
    expected = (torch.tensor([[0, 1]]), torch.tensor([[1, 0]]))

    def public_solver(input_cost: torch.Tensor, *, validate: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Require the original input and selected validation mode."""
        assert input_cost is cost
        assert validate == validation
        return expected

    monkeypatch.setattr(assignment_module, "batch_linear_assignment_indices", public_solver)

    operation = benchmark._backend_callable("public_indices", validation)

    assert operation is not None
    assert operation(cost) is expected


def test_public_indices_case_is_unavailable_without_public_pair_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record an unavailable lane on older package releases missing the pair API."""
    monkeypatch.delattr(assignment_module, "batch_linear_assignment_indices")
    monkeypatch.setattr(assignment_module, "_load_triton_backend", lambda: pytest.fail("private solver must not load"))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)

    record = benchmark._case_record(
        run_id="test-run",
        backend="public_indices",
        validation="full",
        batch=1,
        workers=3,
        tasks=2,
        dtype_name="float32",
        seed=320,
        warmup=0,
        repetitions=1,
    )

    assert record["status"] == "backend_unavailable"
    assert record["acceptance_eligible"] is False


@pytest.mark.parametrize(
    ("loaded_module", "expected"),
    [
        pytest.param("torch_linear_assignment._triton", "triton", id="current-triton"),
        pytest.param("torch_linear_assignment._backend", "legacy_cuda", id="pypi-legacy"),
        pytest.param(None, "scipy_fallback", id="no-loaded-gpu-backend"),
    ],
)
@pytest.mark.parametrize("backend", ["public_cuda", "public_indices"])
def test_public_lane_identifies_executed_backend(
    monkeypatch: pytest.MonkeyPatch,
    loaded_module: str | None,
    expected: str,
    backend: str,
) -> None:
    """Classify releases that identify their GPU implementation by loaded module."""
    monkeypatch.delattr(assignment_module, "_uses_triton")
    monkeypatch.delitem(sys.modules, "torch_linear_assignment._triton", raising=False)
    monkeypatch.delitem(sys.modules, "torch_linear_assignment._backend", raising=False)
    if loaded_module is not None:
        monkeypatch.setitem(sys.modules, loaded_module, ModuleType(loaded_module))

    assert benchmark._backend_implementation(backend, torch.empty((1, 2, 2))) == expected


def test_discoverable_triton_module_does_not_mislabel_scipy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent source discoverability from standing in for a successful public dispatch."""
    monkeypatch.setattr(benchmark.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 0))
    monkeypatch.delitem(sys.modules, "torch_linear_assignment._triton", raising=False)

    assert benchmark._backend_implementation("public_cuda", torch.empty((1, 2, 2))) == "scipy_fallback"


@pytest.mark.parametrize(
    ("batch", "triton_usable", "expected"),
    [
        pytest.param(1, True, "scipy_host_routed", id="host-routed"),
        pytest.param(16, True, "triton", id="triton-routed"),
        pytest.param(16, False, "scipy_fallback", id="triton-unusable"),
    ],
)
@pytest.mark.parametrize("backend", ["public_cuda", "public_indices"])
def test_public_attribution_follows_shape_dispatch(monkeypatch, batch, triton_usable, expected, backend):
    """Tell deliberate host routing from kernel execution and from the fallback even when Triton is loaded."""
    monkeypatch.setattr(assignment_module, "_cuda_uses_triton", lambda _cost: triton_usable)
    monkeypatch.setattr(assignment_module, "_warn_cuda_fallback", lambda: None)
    module = ModuleType("torch_linear_assignment._triton")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cost = SimpleNamespace(is_cuda=True, shape=(batch, 300, 300), device=torch.device("cuda:0"))

    assert benchmark._backend_implementation(backend, cost) == expected


def test_public_cuda_attribution_without_a_usability_probe_reports_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A release that cannot say whether Triton was usable never earns the host-routed label."""
    monkeypatch.setattr(assignment_module, "_uses_triton", lambda _cost: False)
    monkeypatch.delattr(assignment_module, "_cuda_uses_triton")
    module = ModuleType("torch_linear_assignment._triton")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cost = SimpleNamespace(is_cuda=True, shape=(1, 300, 300), device=torch.device("cuda:0"))

    assert benchmark._backend_implementation("public_cuda", cost) == "scipy_fallback"


def test_loaded_implementation_metadata_hashes_the_executed_module(tmp_path: Path) -> None:
    """Prevent a backend label from lacking the loaded implementation artifact identity."""
    module_path = tmp_path / "_triton.py"
    module_path.write_text("VALUE = 1\n", encoding="utf-8")
    module = ModuleType("torch_linear_assignment._triton")
    module.__file__ = str(module_path)
    sys.modules[module.__name__] = module
    try:
        metadata = benchmark._implementation_metadata("triton")
    finally:
        sys.modules.pop(module.__name__, None)

    assert metadata == {
        "module": "torch_linear_assignment._triton",
        "origin": str(module_path.resolve()),
        "sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
    }


def test_attach_cpu_speedups_pairs_measured_public_cuda_with_scipy() -> None:
    """Prevent GPU timings from omitting their required comparable CPU speedups."""
    records = [
        {
            "backend": "scipy",
            "implementation": "scipy",
            "status": "measured",
            "shape": {"batch": 16, "workers": 300, "tasks": 600},
            "input_dtype": "float32",
            "seed": 32,
            "input_sha256": "same-input",
            "process_statistics": {"status": "measured"},
            "timing": {"cold_first_call_ms": 20.0, "warm_ms": {"median": 10.0, "p95": 12.0}},
        },
        {
            "backend": "public_cuda",
            "implementation": "triton",
            "status": "measured",
            "shape": {"batch": 16, "workers": 300, "tasks": 600},
            "input_dtype": "float32",
            "seed": 32,
            "input_sha256": "same-input",
            "process_statistics": {"status": "measured"},
            "timing": {"cold_first_call_ms": 5.0, "warm_ms": {"median": 2.0, "p95": 3.0}},
        },
    ]

    benchmark._attach_cpu_speedups(records)

    assert records[1]["speedup_vs_scipy_cpu"] == {
        "cold_first_call": 4.0,
        "warm_median": 5.0,
        "warm_p95": 4.0,
    }
    assert "speedup_withheld" not in records[1]


@pytest.mark.parametrize(
    ("gpu_change", "reason"),
    [
        pytest.param({"implementation": "scipy_fallback"}, "ran scipy_fallback", id="scipy-fallback"),
        pytest.param({"implementation": "scipy_host_routed"}, "ran scipy_host_routed", id="host-routed"),
        pytest.param({"input_sha256": "other-input"}, "input digest", id="different-input"),
        pytest.param({"input_sha256": None}, "input digest", id="missing-digest"),
    ],
)
def test_attach_cpu_speedups_withholds_rows_without_comparable_gpu_work(
    gpu_change: dict[str, Any], reason: str
) -> None:
    """A row that solved on the host, or solved another input, records why it has no speedup."""
    gpu = {**_round_record("public_cuda", 0, 2.0), **gpu_change}
    records = [_round_record("scipy", 0, 10.0), gpu]

    benchmark._attach_cpu_speedups(records)

    assert "speedup_vs_scipy_cpu" not in gpu
    assert reason in gpu["speedup_withheld"]


def _rounds_without_statistics(*rounds: dict[str, Any]) -> list[dict[str, Any]]:
    """Return round records as the workers write them, before the rounds are aggregated."""
    return [{key: value for key, value in record.items() if key != "process_statistics"} for record in rounds]


@pytest.mark.parametrize("failed_lane", ["public_cuda", "scipy"])
def test_raw_records_get_no_speedup_when_a_lane_lost_a_process_round(failed_lane: str) -> None:
    """A round that timed out in either lane leaves the measured rounds of that lane without a speedup."""
    rounds = {
        backend: [_round_record(backend, 0, 2.0 if backend == "public_cuda" else 10.0)]
        for backend in ("scipy", "public_cuda")
    }
    for backend, measured in rounds.items():
        measured.append(
            _unmeasured_round(backend, 1, "worker_timeout")
            if backend == failed_lane
            else _round_record(backend, 1, 2.0 if backend == "public_cuda" else 10.0)
        )
    records = _rounds_without_statistics(*rounds["scipy"], *rounds["public_cuda"])

    benchmark._attach_process_statistics(records, 2)
    benchmark._attach_cpu_speedups(records)

    measured_gpu = [r for r in records if r["backend"] == "public_cuda" and r["status"] == "measured"]
    assert measured_gpu
    assert all("speedup_vs_scipy_cpu" not in record for record in measured_gpu)
    assert all("did not complete" in record.get("speedup_withheld", "") for record in measured_gpu)


@pytest.mark.parametrize(
    "failed_rounds", [pytest.param((1,), id="one-scipy-round"), pytest.param((0, 1), id="every-scipy-round")]
)
def test_raw_records_name_the_scipy_round_a_gpu_round_lacks(failed_rounds: tuple[int, ...]) -> None:
    """A GPU round whose SciPy round failed records why it has no speedup instead of carrying neither field."""
    records = _rounds_without_statistics(
        *(
            _unmeasured_round("scipy", index, "worker_timeout")
            if index in failed_rounds
            else _round_record("scipy", index, 10.0)
            for index in range(2)
        ),
        *(_round_record("public_cuda", index, 2.0) for index in range(2)),
    )

    benchmark._attach_process_statistics(records, 2)
    benchmark._attach_cpu_speedups(records)

    gpu = {record["process_round"]: record for record in records if record["backend"] == "public_cuda"}
    for index in failed_rounds:
        assert "speedup_vs_scipy_cpu" not in gpu[index]
        assert gpu[index]["speedup_withheld"] == "the SciPy lane did not complete this process round (worker_timeout)"


def test_raw_records_leave_the_speedup_blank_without_a_scipy_lane() -> None:
    """A run that never asked for SciPy has nothing to compare, so its raw records carry no withheld reason."""
    records = _rounds_without_statistics(*(_round_record("public_cuda", index, 2.0) for index in range(2)))

    benchmark._attach_process_statistics(records, 2)
    benchmark._attach_cpu_speedups(records)

    assert all("speedup_withheld" not in record and "speedup_vs_scipy_cpu" not in record for record in records)


def test_raw_records_keep_the_speedup_when_every_process_round_completed() -> None:
    """Complete rounds in both lanes still carry the speedup of each round."""
    records = _rounds_without_statistics(
        _round_record("scipy", 0, 10.0),
        _round_record("scipy", 1, 10.0),
        _round_record("public_cuda", 0, 2.0),
        _round_record("public_cuda", 1, 2.0),
    )

    benchmark._attach_process_statistics(records, 2)
    benchmark._attach_cpu_speedups(records)

    gpu = [record for record in records if record["backend"] == "public_cuda"]
    assert [record["speedup_vs_scipy_cpu"]["warm_median"] for record in gpu] == [5.0, 5.0]
    assert all("speedup_withheld" not in record for record in gpu)


def test_format_table_keeps_cold_time_and_paired_warm_speedup_visible() -> None:
    """Prevent compact output from hiding the required cold latency or CPU/GPU comparison."""
    table = benchmark._format_table(
        [
            {
                "run_label": "development-triton",
                "backend": "public_cuda",
                "implementation": "triton",
                "validation_mode": "full",
                "input_dtype": "float32",
                "shape": {"batch": 16, "workers": 300, "tasks": 600},
                "status": "measured",
                "timing": {
                    "cold_first_call_ms": 50.0,
                    "warm_ms": {"median": 2.0, "p95": 3.0},
                },
                "speedup_vs_scipy_cpu": {"warm_median": 5.0},
                "parity": {"exact": True},
            }
        ]
    )

    assert "cold ms" in table
    assert "CPU/GPU warm" in table
    assert "development-triton" in table
    assert "50.0" in table
    assert "5.0x" in table


def test_format_table_delegates_alignment_to_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent the benchmark from regaining custom table-width machinery."""
    calls: list[tuple[list[list[str]], list[str]]] = []

    class Frame:
        """Stand in for the small DataFrame surface used by the formatter."""

        def to_string(self, *, index: bool, justify: str) -> str:
            """Validate formatting options and return a stable sentinel table."""
            assert index is False
            assert justify == "left"
            return "pandas table"

    def data_frame(rows: list[list[str]], *, columns: list[str]) -> Frame:
        """Capture table rows and columns passed to pandas."""
        calls.append((rows, columns))
        return Frame()

    monkeypatch.setattr(benchmark.pd, "DataFrame", data_frame)

    table = benchmark._format_table([{"status": "gpu_skipped"}])

    assert table == "pandas table"
    assert calls[0][0][0][6] == "gpu_skipped"
    assert calls[0][1][0:3] == ["run", "backend", "validation"]


def test_parity_diagnostics_report_replayable_objective_mismatch() -> None:
    """Prevent parity failures from omitting the matrix and objective evidence needed for replay."""
    cost = torch.tensor(
        [
            [[1.0, 8.0], [7.0, 2.0]],
            [[4.0, 3.0], [2.0, 5.0]],
        ],
        dtype=torch.bfloat16,
    )
    expected = torch.tensor([[0, 1], [1, 0]])
    actual = torch.tensor([[0, 1], [0, 1]])

    diagnostics = benchmark._parity_diagnostics(
        cost=cost,
        expected=expected,
        actual=actual,
        result_call="timed:2",
        expected_device=cost.device,
    )

    assert diagnostics == {
        "input_sha256": hashlib.sha256(cost.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "result_call": "timed:2",
        "contract_violations": [],
        "output_contract": {
            "expected_shape": [2, 2],
            "actual_shape": [2, 2],
            "expected_dtype": "torch.int64",
            "actual_dtype": "torch.int64",
            "expected_device": "cpu",
            "actual_device": "cpu",
            "assignment_range": [-1, 1],
        },
        "mismatch_count": 1,
        "mismatched_batch_indices": [1],
        "expected_objectives": [5.0],
        "actual_objectives": [9.0],
        "first_mismatch": {
            "batch_index": 1,
            "expected_assignment": [1, 0],
            "actual_assignment": [0, 1],
        },
    }
    assert (
        benchmark._parity_diagnostics(
            cost=cost,
            expected=expected,
            actual=expected,
            result_call="cold",
            expected_device=cost.device,
        )
        is None
    )


@pytest.mark.parametrize(
    ("actual", "violation"),
    [
        pytest.param(torch.tensor([[0, 1]], dtype=torch.int32), "dtype", id="wrong-dtype"),
        pytest.param(torch.tensor([[0]]), "shape", id="wrong-shape"),
        pytest.param(torch.tensor([[0, 2]]), "assignment_range", id="out-of-range"),
    ],
)
def test_parity_diagnostics_report_output_contract_violations(
    actual: torch.Tensor,
    violation: str,
) -> None:
    """Prevent malformed backend outputs from crashing or bypassing benchmark evidence."""
    cost = torch.tensor([[[1.0, 8.0], [7.0, 2.0]]])
    expected = torch.tensor([[0, 1]])

    diagnostics = benchmark._parity_diagnostics(
        cost=cost,
        expected=expected,
        actual=actual,
        result_call="cold",
        expected_device=cost.device,
    )

    assert diagnostics is not None
    assert diagnostics["contract_violations"] == [violation]
    assert diagnostics["output_contract"]["expected_shape"] == [1, 2]
    assert diagnostics["output_contract"]["actual_shape"] == list(actual.shape)


def test_parity_diagnostics_report_wrong_output_device() -> None:
    """Prevent exact CPU values from satisfying a CUDA-result device contract."""
    cost = torch.tensor([[[1.0, 8.0], [7.0, 2.0]]])
    expected = torch.tensor([[0, 1]])

    diagnostics = benchmark._parity_diagnostics(
        cost=cost,
        expected=expected,
        actual=expected.clone(),
        result_call="cold",
        expected_device=torch.device("meta"),
    )

    assert diagnostics is not None
    assert diagnostics["contract_violations"] == ["device"]


def test_time_call_synchronizes_immediately_before_and_after_cuda_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent asynchronous CUDA work from escaping either sample boundary."""
    events: list[str] = []
    cost = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: events.append("synchronize"))

    elapsed_ms, result = benchmark._time_call(lambda _cost: events.append("operation") or "result", cost)

    assert elapsed_ms >= 0
    assert result == "result"
    assert events == ["synchronize", "operation", "synchronize"]


def test_case_record_times_cold_before_constructing_the_scipy_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent correctness setup from warming the backend's claimed first solver call."""
    events: list[str] = []
    expected = torch.tensor([[0, 1]])

    def operation(_cost: torch.Tensor) -> torch.Tensor:
        """Record solver execution order and return the expected assignment."""
        events.append("operation")
        return expected

    def oracle(_cost: torch.Tensor) -> torch.Tensor:
        """Record oracle construction order and return the expected assignment."""
        events.append("oracle")
        return expected

    def time_call(callable_: object, cost: torch.Tensor) -> tuple[float, torch.Tensor]:
        """Record timer entry before invoking the supplied solver."""
        events.append("timer")
        return 1.0, callable_(cost)  # type: ignore[operator]

    monkeypatch.setattr(benchmark, "_backend_callable", lambda _backend, _validation: operation)
    monkeypatch.setattr(benchmark, "_scipy_oracle", oracle)
    monkeypatch.setattr(benchmark, "_time_call", time_call)

    benchmark._case_record(
        run_id="test-run",
        backend="scipy",
        validation="full",
        batch=1,
        workers=2,
        tasks=2,
        dtype_name="float32",
        seed=320,
        warmup=0,
        repetitions=1,
    )

    assert events[:3] == ["timer", "operation", "oracle"]


def test_case_record_generates_float64_inputs_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent float64 evidence from containing only converted float32 random values."""
    original_randn = torch.randn
    generated_dtypes: list[torch.dtype | None] = []

    def randn(*args: object, **kwargs: object) -> torch.Tensor:
        """Capture the requested random dtype before delegating to Torch."""
        generated_dtypes.append(kwargs.get("dtype"))  # type: ignore[arg-type]
        return original_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", randn)

    record = benchmark._case_record(
        run_id="test-run",
        backend="scipy",
        validation="full",
        batch=1,
        workers=2,
        tasks=2,
        dtype_name="float64",
        seed=320,
        warmup=0,
        repetitions=1,
    )

    assert record["status"] == "measured"
    assert generated_dtypes == [torch.float64]
    assert record["input_dtype"] == "float64"
    assert len(record["input_sha256"]) == 64
    assert record["timing"]["warm_ms"]["samples"]
    assert record["measurement_scope"]["kind"] == "cpu_solver_latency"
    assert "CUDA completion synchronization" not in record["measurement_scope"]["included"]
    assert "host-to-device input transfer" not in record["measurement_scope"]["excluded"]


def test_case_matrix_interleaves_backends_and_reverses_each_process_round() -> None:
    """Prevent backend-major ordering from systematically biasing one implementation."""
    arguments = argparse.Namespace(
        backends=["scipy", "public_cuda"],
        workers=2,
        tasks=[2],
        batches=[1],
        dtypes=["float32"],
        validation_modes=["full"],
        process_rounds=2,
        backend_order="alternate",
    )

    cases = benchmark._case_matrix(arguments)

    assert [case[1] for case in cases] == ["scipy", "public_cuda", "public_cuda", "scipy"]
    assert [case[0] for case in cases] == [0, 0, 1, 1]


def test_default_arguments_keep_the_single_worker_cross_product(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent the preset option from changing the default workload."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py"])

    arguments = benchmark._arguments()

    assert arguments.preset is None
    assert benchmark._case_shapes(arguments) == [
        (batch, 300, tasks) for batch in (16, 50, 208, 624) for tasks in (100, 300, 600)
    ]


def test_default_validation_modes_satisfy_the_validation_overhead_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that leaves validation modes at their default must be able to pass the completeness gate."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--preset", "rfdetr", "--backends", "scipy,public_cuda,triton"])

    arguments = benchmark._arguments()

    triton_modes: dict[tuple[int, int, int], set[str]] = {}
    for _, backend, validation, batch, workers, tasks, _ in benchmark._case_matrix(arguments):
        if backend == "triton":
            triton_modes.setdefault((batch, workers, tasks), set()).add(validation)
    assert triton_modes
    assert all(modes == set(benchmark._VALIDATION_MODES) for modes in triton_modes.values())


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        pytest.param(
            "rfdetr", [(batch, 300, tasks) for batch in (52, 208, 624) for tasks in (1, 2, 5, 10, 20, 30)], id="rfdetr"
        ),
        pytest.param("wide", [(208, 300, 300), (208, 300, 600), (208, 512, 512), (832, 300, 60)], id="wide"),
        pytest.param("readme", [(208, 300, 100), (208, 300, 300), (208, 300, 600)], id="readme"),
    ],
)
def test_preset_runs_its_explicit_shapes_with_per_shape_worker_counts(
    monkeypatch: pytest.MonkeyPatch, preset: str, expected: list[tuple[int, int, int]]
) -> None:
    """Prevent a preset from collapsing to one worker count or dropping a shape."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark.py", "--preset", preset, "--backends", "scipy", "--dtypes", "float32", "--process-rounds", "1"],
    )
    arguments = benchmark._arguments()

    cases = benchmark._case_matrix(arguments)

    assert [(case[3], case[4], case[5]) for case in cases] == expected


@pytest.mark.parametrize("dimension", [["--workers", "8"], ["--tasks", "8"], ["--batches", "8"]])
def test_preset_rejects_explicit_shape_dimensions(monkeypatch: pytest.MonkeyPatch, dimension: list[str]) -> None:
    """Prevent a preset run from silently ignoring a requested dimension."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--preset", "rfdetr", *dimension])

    with pytest.raises(SystemExit):
        benchmark._arguments()


def test_kernel_timing_is_unavailable_without_a_loaded_triton_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent SciPy and legacy rows from importing or claiming a Triton kernel time."""
    monkeypatch.delitem(sys.modules, "torch_linear_assignment._triton", raising=False)

    timing = benchmark._kernel_event_timing(
        torch.zeros((1, 2, 2)), "scipy", repetitions=3, expected=torch.zeros((1, 2))
    )

    assert timing["status"] == "unavailable"
    assert "torch_linear_assignment._triton" not in sys.modules


def test_kernel_timing_keeps_input_preparation_outside_the_event_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent wrapper-side preparation or validation reads from inflating kernel-only time."""
    events: list[str] = []

    class Cost:
        """Stand in for a tall CUDA cost, recording the preparation it receives."""

        is_cuda = True
        device = torch.device("cuda:0")
        dtype = torch.float16
        shape = (2, 5, 3)

        def numel(self) -> int:
            return 30

        def to(self, dtype: torch.dtype) -> "Cost":
            events.append(f"to:{dtype}")
            return self

        def transpose(self, *_dims: int) -> "Cost":
            events.append("transpose")
            return self

        def contiguous(self) -> "Cost":
            events.append("contiguous")
            return self

    class Event:
        """Record event placement and report a fixed elapsed time."""

        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            events.append("record")

        def synchronize(self) -> None:
            events.append("event-sync")

        def elapsed_time(self, _end: "Event") -> float:
            return 2.0

    backend = ModuleType("torch_linear_assignment._triton")
    expected = torch.tensor([[0, 1, -1]])

    def solve(_cost: object, validation: str) -> tuple[torch.Tensor, torch.Tensor]:
        events.append(f"solve:{validation}")
        return expected, expected

    backend._solve = solve  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_linear_assignment._triton", backend)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "device", lambda _device: contextlib.nullcontext())

    timing = benchmark._kernel_event_timing(Cost(), "triton", repetitions=2, expected=expected)  # type: ignore[arg-type]

    assert events[:4] == ["to:torch.float32", "transpose", "contiguous", "solve:off"]
    assert events[4:] == ["sync", "record", "solve:off", "record", "event-sync"] * 2
    assert timing["status"] == "measured"
    assert timing["median"] == 2.0
    assert timing["timer"] == "cuda_events"
    assert "in-kernel validation" in timing["included"]
    assert "host validation readback and error reporting" in timing["excluded"]
    assert "input validation" not in timing["excluded"]

    backend._solve = lambda _cost, _validation: (torch.zeros_like(expected), torch.zeros_like(expected))  # type: ignore[attr-defined]
    failure = benchmark._kernel_event_timing(Cost(), "triton", repetitions=2, expected=expected)  # type: ignore[arg-type]
    assert failure == {"status": "parity_failed", "result_call": "kernel_warmup"}

    calls = iter([(torch.zeros_like(expected), expected), (expected, torch.zeros_like(expected))])
    backend._solve = lambda _cost, _validation: next(calls)  # type: ignore[attr-defined]
    failure = benchmark._kernel_event_timing(Cost(), "triton", repetitions=2, expected=expected)  # type: ignore[arg-type]
    assert failure == {"status": "parity_failed", "result_call": "kernel_timed:0"}


def test_kernel_timing_releases_each_launch_workspace_before_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    """The solver returns views of its whole workspace, so keeping one across launches doubles the peak."""
    expected = torch.tensor([[1, 0]])
    returned: list[weakref.ref[torch.Tensor]] = []
    launches = 0

    def solve(_cost: object, validation: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Fail if any earlier launch's outputs are still referenced when the next one allocates."""
        nonlocal launches
        assert validation == "off"
        assert all(reference() is None for reference in returned), "an earlier launch's workspace is still alive"
        launches += 1
        outputs = (expected.clone(), expected.clone())
        returned.extend(weakref.ref(output) for output in outputs)
        return outputs

    backend = ModuleType("torch_linear_assignment._triton")
    backend._solve = solve  # type: ignore[attr-defined]
    cost = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"), dtype=torch.float32, shape=(1, 2, 2))
    cost.numel = lambda: 4
    cost.to = lambda _dtype: cost
    cost.contiguous = lambda: cost
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda _end: 1.5)
    monkeypatch.setitem(sys.modules, "torch_linear_assignment._triton", backend)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_options: event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: contextlib.nullcontext())

    timing = benchmark._kernel_event_timing(cost, "triton", repetitions=3, expected=expected)  # type: ignore[arg-type]

    assert launches == 4
    assert timing["status"] == "measured"
    assert timing["samples"] == [1.5, 1.5, 1.5]


def test_format_table_shows_kernel_only_time_beside_the_public_call() -> None:
    """Prevent kernel-only evidence from staying hidden in the JSONL record."""
    table = benchmark._format_table(
        [
            {
                "backend": "public_cuda",
                "status": "measured",
                "timing": {"warm_ms": {"median": 2.0, "p95": 3.0}, "kernel_ms": {"median": 1.25}},
            }
        ]
    )

    assert "solver median ms" in table
    assert "1.25" in table


@pytest.mark.parametrize(
    ("backend", "implementation", "label"),
    [
        ("public_cuda", "triton", "public_cuda/triton"),
        ("public_cuda", "scipy_fallback", "public_cuda/scipy_fallback"),
        ("triton", "triton", "triton"),
        ("scipy", "scipy", "scipy"),
        (None, None, "-"),
    ],
)
def test_format_table_tells_the_public_call_from_the_private_triton_lane(
    backend: str | None, implementation: str | None, label: str
) -> None:
    """Prevent the public call and the private Triton lane from printing as two identical rows."""
    record = {"status": "measured", "backend": backend, "implementation": implementation}

    table = benchmark._format_table([record])

    assert table.splitlines()[1].split()[1] == label


def _round_record(backend: str, process_round: int, warm: float, *, exact: bool = True) -> dict[str, Any]:
    """Build one measured fresh-process round of the batch-2, 3 x 4 case, with complete round evidence."""
    implementation = "triton" if backend != "scipy" else "scipy"
    return {
        "record_type": "case",
        "run_label": "current",
        "backend": backend,
        "implementation": implementation,
        "validation_mode": "full",
        "input_dtype": "float32",
        "seed": 320,
        "input_sha256": "same-input",
        "shape": {"batch": 2, "workers": 3, "tasks": 4},
        "status": "measured",
        "process_round": process_round,
        "process_isolated": True,
        "process_statistics": {"status": "measured"},
        "timing": {
            "cold_first_call_ms": 100.0 + process_round,
            "warm_ms": {"median": warm, "p95": warm + process_round},
            **({"kernel_ms": {"median": warm / 2}} if backend != "scipy" else {}),
        },
        "parity": {"exact": exact},
    }


def _unmeasured_round(backend: str, process_round: int, status: str) -> dict[str, Any]:
    """Build the status row a failed or timed-out worker leaves for one round of the batch-2 case."""
    record = _round_record(backend, process_round, 0.0)
    for name in ("implementation", "input_sha256", "process_statistics", "timing", "parity"):
        del record[name]
    return {**record, "status": status}


def _speedup_cell(table: str, row_index: int) -> str:
    """Return the CPU/GPU column's cell of one table row, read from the header's column position."""
    header, *rows = table.splitlines()
    return rows[row_index][header.index("CPU/GPU warm") :].split()[0]


def test_summarize_rounds_prints_one_row_of_medians_per_case() -> None:
    """Prevent a multi-round run from printing every round, which buries the comparison."""
    skipped = {"status": "gpu_skipped", "details": ["no GPU"]}
    records = [
        *(_round_record("scipy", index, warm) for index, warm in enumerate([30.0, 10.0, 20.0])),
        *(_round_record("public_cuda", index, warm) for index, warm in enumerate([2.0, 1.0, 4.0])),
        skipped,
    ]

    scipy_row, public_row, skipped_row = benchmark._summarize_rounds(records)

    assert scipy_row["process_rounds"] == public_row["process_rounds"] == 3
    assert scipy_row["timing"]["warm_ms"] == {"median": 20.0, "p95": 30.0}
    assert scipy_row["timing"]["cold_first_call_ms"] == 101.0
    assert public_row["timing"]["kernel_ms"] == {"median": 1.0}
    assert public_row["speedup_vs_scipy_cpu"] == {"warm_median": 10.0}
    assert public_row["parity"] == {"exact": True}
    assert skipped_row is skipped


@pytest.mark.parametrize(
    ("cache_policy", "label"),
    [
        pytest.param("empty_unique_triton_cache", "empty", id="empty-cache"),
        pytest.param("populated_triton_cache", "populated", id="populated-cache"),
    ],
)
def test_summary_preserves_the_measured_triton_cache_mode(cache_policy: str, label: str) -> None:
    """Carry the measured cache policy through round aggregation to the printed table."""
    first = {**_round_record("triton", 0, 2.0), "cold_compilation": {"cache_policy": cache_policy}}
    second = {**_round_record("triton", 1, 1.0), "cold_compilation": {"cache_policy": cache_policy}}

    header, row = benchmark._format_table(benchmark._summarize_rounds([first, second])).splitlines()

    cache_column = header.index("Triton cache")
    assert row[cache_column:].split()[0] == label


def test_summarize_rounds_never_lists_a_missing_round_as_none() -> None:
    """Prevent a record without a round from adding a ``None`` id that skews the CPU pairing."""
    record = _round_record("triton", 0, 1.0)
    del record["process_round"]

    (row,) = benchmark._summarize_rounds([record])

    assert row["round_ids"] == [0]


def test_summarize_rounds_reports_a_parity_miss_in_any_round() -> None:
    """Prevent the median row from hiding one round that missed exact parity."""
    records = [_round_record("triton", 0, 1.0), _round_record("triton", 1, 1.0, exact=False)]

    (row,) = benchmark._summarize_rounds(records)

    assert row["parity"] == {"exact": False}
    assert "no" in benchmark._format_table([row]).splitlines()[1].split()


def test_summarize_rounds_rejects_unpaired_and_failed_rounds() -> None:
    """A failed round cannot leave an exact speedup in the aggregate."""
    failed = _round_record("public_cuda", 0, 3.0, exact=False)
    failed["status"] = "parity_failed"
    records = [_round_record("scipy", 0, 10.0), _round_record("public_cuda", 1, 2.0), failed]

    _, gpu, _ = benchmark._summarize_rounds(records)

    assert gpu["parity"]["exact"] is False
    assert "speedup_vs_scipy_cpu" not in gpu


def test_summarize_rounds_marks_a_worker_failure_as_unknown_parity() -> None:
    """A missing result cannot support an exact-parity claim."""
    failed = _round_record("public_cuda", 1, 3.0)
    failed["status"] = "worker_failed"
    del failed["parity"]
    records = [_round_record("scipy", 0, 10.0), _round_record("public_cuda", 0, 2.0), failed]

    _, gpu, _ = benchmark._summarize_rounds(records)

    assert gpu["parity"]["exact"] is None
    assert "speedup_vs_scipy_cpu" not in gpu


@pytest.mark.parametrize(
    ("gpu_change", "changed_rounds", "reason"),
    [
        pytest.param({"implementation": "scipy_fallback"}, (0, 1), "ran scipy_fallback", id="scipy-fallback"),
        pytest.param({"implementation": "scipy_host_routed"}, (0, 1), "ran scipy_host_routed", id="host-routed"),
        pytest.param({"input_sha256": "other-input"}, (1,), "input digest", id="mismatched-round-digest"),
        pytest.param({"process_statistics": {"status": "incomplete"}}, (0, 1), "incomplete", id="incomplete-rounds"),
    ],
)
def test_summary_withholds_the_speedup_of_a_row_without_comparable_gpu_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    gpu_change: dict[str, Any],
    changed_rounds: tuple[int, ...],
    reason: str,
) -> None:
    """A SciPy-run public call, another input, or missing rounds print a marker and a reason, never a ratio."""
    records = [
        *(_round_record("scipy", index, 10.0) for index in range(2)),
        *(
            {**_round_record("public_cuda", index, 2.0), **(gpu_change if index in changed_rounds else {})}
            for index in range(2)
        ),
    ]

    _, gpu = benchmark._summarize_rounds(records)
    benchmark._print_summary(records, tmp_path / "results.jsonl")

    assert "speedup_vs_scipy_cpu" not in gpu
    assert reason in gpu["speedup_withheld"]
    printed = capsys.readouterr().out
    assert _speedup_cell(printed.split("\n\n")[0], 1) == "withheld"
    assert "CPU/GPU speedup withheld:" in printed
    assert reason in printed


def test_summary_leaves_the_speedup_blank_without_a_scipy_lane() -> None:
    """A run that never asked for SciPy has nothing to compare, so it shows no withheld marker."""
    (gpu,) = benchmark._summarize_rounds([_round_record("public_cuda", index, 2.0) for index in range(2)])

    assert "speedup_withheld" not in gpu
    assert _speedup_cell(benchmark._format_table([gpu]), 0) == "-"


@pytest.mark.parametrize(
    "incomplete_round",
    [
        pytest.param(_unmeasured_round("scipy", 1, "worker_timeout"), id="timed-out-round"),
        pytest.param(None, id="incomplete-process-statistics"),
    ],
)
def test_summary_never_claims_scipy_parity_without_every_round(incomplete_round: dict[str, Any] | None) -> None:
    """A SciPy row whose rounds did not all complete cannot print an exact-parity claim."""
    measured = [_round_record("scipy", 0, 10.0), _round_record("scipy", 2, 12.0)]
    if incomplete_round is None:
        for record in measured:
            record["process_statistics"] = {"status": "incomplete"}
    records = [*measured, *([incomplete_round] if incomplete_round else [])]

    scipy_row = benchmark._summarize_rounds(records)[0]

    assert scipy_row["parity"]["exact"] is None
    parity_column = benchmark._format_table([scipy_row]).splitlines()
    assert parity_column[1][parity_column[0].index("exact parity") :].split()[0] == "-"


def test_process_statistics_require_every_fresh_process_round() -> None:
    """Prevent one cold sample from being presented as repeated process-cold evidence."""
    records = [
        {
            "backend": "public_cuda",
            "implementation": "triton",
            "status": "measured",
            "process_round": process_round,
            "process_isolated": True,
            "validation_mode": "full",
            "shape": {"batch": 1, "workers": 2, "tasks": 2},
            "input_dtype": "float32",
            "seed": 320,
            "input_sha256": "same-input",
            "timing": {
                "cold_first_call_ms": cold,
                "warm_ms": {"median": warm, "p95": warm, "samples": [warm]},
            },
            "acceptance_eligible": True,
        }
        for process_round, cold, warm in ((0, 30.0, 10.0), (1, 24.0, 8.0), (2, 27.0, 9.0))
    ]

    benchmark._attach_process_statistics(records, required_rounds=3)

    statistics = records[0]["process_statistics"]
    assert statistics["status"] == "measured"
    assert statistics["rounds"] == [0, 1, 2]
    assert statistics["cold_first_call_ms"] == {
        "samples": [30.0, 24.0, 27.0],
        "median": 27.0,
        "p95": 30.0,
    }
    assert statistics["warm_median_ms"]["median"] == 9.0
    assert records[0]["cold_compilation"]["cache_policy"] == "empty_unique_triton_cache"


def test_process_statistics_keep_the_populated_cache_policy_of_their_workers() -> None:
    """Prevent cached-start evidence from being labelled as an empty-cache measurement."""
    records = [
        {
            "backend": "triton",
            "implementation": "triton",
            "status": "measured",
            "process_round": process_round,
            "process_isolated": True,
            "validation_mode": "full",
            "shape": {"batch": 1, "workers": 2, "tasks": 2},
            "input_dtype": "float32",
            "seed": 320,
            "input_sha256": "same-input",
            "timing": {"cold_first_call_ms": 20.0, "warm_ms": {"median": 1.0, "p95": 1.0, "samples": [1.0]}},
            "cold_compilation": {"cache_policy": "populated_triton_cache"},
        }
        for process_round in range(2)
    ]

    benchmark._attach_process_statistics(records, required_rounds=2)

    assert records[0]["cold_compilation"]["cache_policy"] == "populated_triton_cache"


def test_process_statistics_do_not_claim_triton_cache_isolation_for_scipy() -> None:
    """Prevent CPU cold rows from inheriting Triton-specific cache claims."""
    record = {
        "backend": "scipy",
        "implementation": "scipy_cpu",
        "status": "measured",
        "process_round": 0,
        "process_isolated": True,
        "validation_mode": "full",
        "shape": {"batch": 1, "workers": 2, "tasks": 2},
        "input_dtype": "float32",
        "seed": 320,
        "input_sha256": "same-input",
        "timing": {
            "cold_first_call_ms": 1.0,
            "warm_ms": {"median": 0.5, "p95": 0.5, "samples": [0.5]},
        },
        "acceptance_eligible": False,
    }

    benchmark._attach_process_statistics([record], required_rounds=1)

    cold = record["cold_compilation"]
    assert cold["cache_policy"] == "not_applicable"
    assert cold["definition"] == ("fresh_process_first_scipy_solver_call_after_package_import_and_input_setup")


def test_process_statistics_reject_missing_rounds() -> None:
    """Prevent incomplete fresh-process sampling from remaining acceptance eligible."""
    record = {
        "backend": "public_cuda",
        "implementation": "triton",
        "status": "measured",
        "process_round": 0,
        "process_isolated": True,
        "validation_mode": "full",
        "shape": {"batch": 1, "workers": 2, "tasks": 2},
        "input_dtype": "float32",
        "seed": 320,
        "input_sha256": "same-input",
        "timing": {
            "cold_first_call_ms": 30.0,
            "warm_ms": {"median": 10.0, "p95": 10.0, "samples": [10.0]},
        },
        "acceptance_eligible": True,
    }

    benchmark._attach_process_statistics([record], required_rounds=3)

    assert record["process_statistics"]["status"] == "incomplete"
    assert record["acceptance_eligible"] is False
    assert benchmark._case_is_complete(record) is False


def test_validation_overhead_uses_all_modes_with_one_identical_input() -> None:
    """Prevent validation timing deltas from comparing different generated costs."""
    records = [
        {
            "backend": "triton",
            "status": "measured",
            "process_round": 0,
            "validation_mode": mode,
            "shape": {"batch": 1, "workers": 2, "tasks": 2},
            "input_dtype": "float32",
            "seed": 320,
            "input_sha256": "same-input",
            "timing": {"warm_ms": {"median": median, "samples": [median]}},
        }
        for mode, median in {
            "off": 10.0,
            "nonfinite_only": 11.0,
            "infeasibility_flag_only": 12.0,
            "full": 14.0,
        }.items()
    ]

    benchmark._attach_validation_overheads(records)

    overhead = records[-1]["validation_overhead"]
    assert overhead["status"] == "measured"
    assert overhead["input_sha256"] == "same-input"
    assert overhead["absolute_vs_off_ms"] == {
        "nonfinite_only": 1.0,
        "infeasibility_flag_only": 2.0,
        "full": 4.0,
    }
    assert overhead["percent_vs_off"] == {
        "nonfinite_only": 10.0,
        "infeasibility_flag_only": 20.0,
        "full": 40.0,
    }
    assert overhead["interaction_ms"] == 1.0
    assert overhead["interaction_percent_vs_off"] == 10.0


def test_incomplete_validation_overhead_is_not_acceptance_evidence() -> None:
    """Prevent a missing validation mode from silently closing the overhead check."""
    records = [
        {
            "backend": "triton",
            "status": "measured",
            "process_round": 0,
            "validation_mode": "off",
            "shape": {"batch": 1, "workers": 2, "tasks": 2},
            "input_dtype": "float32",
            "seed": 320,
            "input_sha256": "same-input",
            "timing": {"warm_ms": {"median": 10.0, "samples": [10.0]}},
            "acceptance_eligible": True,
        }
    ]

    benchmark._attach_validation_overheads(records)

    assert records[0]["validation_overhead"]["status"] == "incomplete"
    assert benchmark._case_is_complete(records[0]) is False


def test_case_record_separates_cold_and_warm_memory_boundaries() -> None:
    """Prevent a single peak allocation value from conflating compilation and warm calls."""
    record = benchmark._case_record(
        run_id="test-run",
        backend="scipy",
        validation="full",
        batch=1,
        workers=2,
        tasks=2,
        dtype_name="float32",
        seed=320,
        warmup=0,
        repetitions=1,
        process_isolated=True,
        cold_cache_policy="empty_unique_triton_cache",
    )

    assert record["memory"]["cold"]["status"] == "not_cuda"
    assert record["memory"]["warm"]["status"] == "not_cuda"
    assert set(record["memory"]["cold"]) >= {
        "allocated_before_bytes",
        "allocated_after_bytes",
        "peak_allocated_bytes",
        "peak_allocated_delta_bytes",
    }
    assert record["cold_compilation"]["cache_policy"] == "not_applicable"
    assert record["cold_compilation"]["cache_directory"] is None
    assert record["timing"]["cold_method"] == (
        "fresh_process_first_scipy_solver_call_after_package_import_and_input_setup"
    )


def test_isolated_case_uses_a_unique_triton_cache_and_records_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent cold evidence from inheriting a prior worker's Triton disk cache."""
    observed: dict[str, object] = {}

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        """Capture the isolated-worker command and its cache environment."""
        observed["command"] = command
        observed["cache_dir"] = kwargs["env"]["TRITON_CACHE_DIR"]  # type: ignore[index]
        observed["timeout"] = kwargs["timeout"]
        return SimpleNamespace(
            returncode=0,
            stdout='__TLA_BENCHMARK_RECORD__={"status": "measured"}\n',
            stderr="",
        )

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    specification = {
        "run_id": "test-run",
        "backend": "triton",
        "validation": "full",
        "batch": 1,
        "workers": 2,
        "tasks": 2,
        "dtype_name": "float32",
        "seed": 320,
        "warmup": 0,
        "repetitions": 1,
    }

    record = benchmark._isolated_case_record(specification)

    assert record == {"status": "measured"}
    assert "--worker-case" in observed["command"]  # type: ignore[operator]
    assert observed["timeout"] == 900.0
    assert Path(str(observed["cache_dir"])).exists() is False


@pytest.mark.parametrize(
    ("backend", "expected_workers"),
    [pytest.param("triton", 2, id="triton-primes"), pytest.param("scipy", 1, id="scipy-skips-priming")],
)
def test_populated_cold_cache_primes_triton_workers_in_one_directory(
    monkeypatch: pytest.MonkeyPatch, backend: str, expected_workers: int
) -> None:
    """Measure a fresh process that finds compiled kernels on disk, and prime only Triton workers."""
    commands: list[list[str]] = []
    cache_dirs: set[str] = set()

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        """Record each worker launch and the cache directory it shares."""
        commands.append(command)
        cache_dirs.add(kwargs["env"]["TRITON_CACHE_DIR"])  # type: ignore[index]
        sample = "measurement" if len(commands) == expected_workers else "priming"
        record = json.dumps({"status": "measured", "sample": sample})
        return SimpleNamespace(returncode=0, stdout=f"{benchmark._WORKER_RECORD_PREFIX}{record}\n", stderr="")

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    specification = {
        "backend": backend,
        "validation": "full",
        "batch": 1,
        "workers": 2,
        "tasks": 2,
        "dtype_name": "float32",
        "seed": 320,
        "warmup": 0,
        "repetitions": 1,
        "cold_cache": "populated",
    }

    record = benchmark._isolated_case_record(specification)

    assert record == {"status": "measured", "sample": "measurement"}
    assert len(commands) == expected_workers
    assert len(cache_dirs) == 1
    worker = json.loads(commands[-1][commands[-1].index("--worker-case") + 1])
    assert worker["cold_cache_policy"] == "populated_triton_cache"
    assert "cold_cache" not in worker


@pytest.mark.parametrize(
    ("priming_exit", "priming_stdout", "priming_stderr", "expected_status", "expected_detail"),
    [
        pytest.param(1, "", "priming exploded", None, "priming exploded", id="nonzero-exit"),
        pytest.param(0, '{"status":"oom","detail":"no memory"}', "", "oom", "no memory", id="zero-exit-oom"),
        pytest.param(
            0,
            '{"status":"parity_failed","parity":{"exact":false},"diagnostics":{"matrix":"replay"}}',
            "",
            "parity_failed",
            "parity_failed",
            id="zero-exit-parity",
        ),
        pytest.param(0, "", "", None, "valid record", id="missing-record"),
        pytest.param(0, "{", "", None, "valid record", id="malformed-record"),
    ],
)
def test_populated_cold_cache_stops_when_the_priming_worker_fails(
    monkeypatch: pytest.MonkeyPatch,
    priming_exit: int,
    priming_stdout: str,
    priming_stderr: str,
    expected_status: str | None,
    expected_detail: str,
) -> None:
    """Never label a cold-compile run as cached when the priming worker did not finish."""
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        """Fail the first (priming) launch."""
        calls.append(command)
        if len(calls) > 1:
            return SimpleNamespace(
                returncode=0, stdout=f'{benchmark._WORKER_RECORD_PREFIX}{{"status":"measured"}}', stderr=""
            )
        stdout = f"{benchmark._WORKER_RECORD_PREFIX}{priming_stdout}" if priming_stdout else ""
        return SimpleNamespace(returncode=priming_exit, stdout=stdout, stderr=priming_stderr)

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    specification = {
        "run_id": "test-run",
        "backend": "triton",
        "validation": "full",
        "batch": 1,
        "workers": 2,
        "tasks": 2,
        "dtype_name": "float32",
        "seed": 320,
        "warmup": 0,
        "repetitions": 1,
        "cold_cache": "populated",
    }

    record = benchmark._isolated_case_record(specification)

    assert len(calls) == 1
    assert record["status"] == "worker_failed"
    assert record["worker_phase"] == "priming"
    assert record.get("priming_status") == expected_status
    assert expected_detail in record["detail"]
    assert record.get("parity") == ({"exact": False} if expected_status == "parity_failed" else None)
    assert record.get("diagnostics") == ({"matrix": "replay"} if expected_status == "parity_failed" else None)
    assert not benchmark._case_is_complete(record)


def test_isolated_case_rejects_measured_payload_from_failed_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent a nonzero worker exit from publishing its last partial payload."""

    def run(*_args: object, **_kwargs: object) -> SimpleNamespace:
        """Return a contradictory subprocess result for the fail-closed check."""
        return SimpleNamespace(
            returncode=7,
            stdout='__TLA_BENCHMARK_RECORD__={"status": "measured", "acceptance_eligible": true}\n',
            stderr="worker crashed after writing its payload",
        )

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    specification = {
        "run_id": "test-run",
        "backend": "triton",
        "validation": "full",
        "batch": 1,
        "workers": 2,
        "tasks": 2,
        "dtype_name": "float32",
        "seed": 320,
        "warmup": 0,
        "repetitions": 1,
    }

    record = benchmark._isolated_case_record(specification)

    assert record["status"] == "worker_failed"
    assert record["acceptance_eligible"] is False
    assert record["detail"] == "worker crashed after writing its payload"


def test_isolated_case_marks_the_fresh_cache_policy_in_worker_specification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent JSONL cold rows from omitting their cache-isolation definition."""
    captured: dict[str, object] = {}

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        """Capture the serialized worker specification."""
        captured["specification"] = json.loads(command[-1])
        return SimpleNamespace(
            returncode=0,
            stdout='__TLA_BENCHMARK_RECORD__={"status": "measured"}\n',
            stderr="",
        )

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    benchmark._isolated_case_record(
        {
            "run_id": "test-run",
            "backend": "triton",
            "validation": "full",
            "batch": 1,
            "workers": 2,
            "tasks": 2,
            "dtype_name": "float32",
            "seed": 320,
            "warmup": 0,
            "repetitions": 1,
            "worker_timeout_seconds": 12.0,
        }
    )

    specification = captured["specification"]
    assert specification["process_isolated"] is True  # type: ignore[index]
    assert specification["cold_cache_policy"] == "empty_unique_triton_cache"  # type: ignore[index]
    assert "worker_timeout_seconds" not in specification  # type: ignore[operator]


def test_isolated_case_returns_a_fail_closed_workload_record_after_actual_worker_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prevent a hung fresh worker from leaving an incomplete benchmark command running."""
    worker = tmp_path / "sleeping-worker.py"
    worker.write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "__file__", str(worker))
    specification = {
        "run_id": "test-run",
        "backend": "triton",
        "validation": "full",
        "batch": 1,
        "workers": 2,
        "tasks": 2,
        "dtype_name": "float32",
        "seed": 320,
        "warmup": 0,
        "repetitions": 1,
        "worker_timeout_seconds": 0.1,
    }

    record = benchmark._isolated_case_record(specification)

    assert record["status"] == "worker_timeout"
    assert record["acceptance_eligible"] is False
    assert record["shape"] == {"batch": 1, "workers": 2, "tasks": 2}
    assert record["worker_timeout_seconds"] == 0.1


def test_isolated_worker_replaces_parent_source_snapshot_with_its_own_provenance() -> None:
    """Prevent fresh-process rows from reporting source metadata captured only by their parent."""
    record = benchmark._isolated_case_record(
        {
            "run_id": "test-run",
            "backend": "scipy",
            "validation": "full",
            "batch": 1,
            "workers": 2,
            "tasks": 2,
            "dtype_name": "float32",
            "seed": 320,
            "warmup": 0,
            "repetitions": 1,
            "run_metadata": {"source": {"benchmark_sha256": "parent-snapshot"}},
        }
    )

    assert record["status"] == "measured"
    assert record["run_metadata"]["source"]["benchmark_sha256"] != "parent-snapshot"
    assert len(record["run_metadata"]["source"]["assignment_module_sha256"]) == 64


def test_nvidia_smi_metadata_is_explicit_when_command_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent absent clock/power telemetry from disappearing silently."""
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError))

    assert benchmark._nvidia_smi_metadata() == {
        "status": "unavailable",
        "reason": "nvidia-smi executable not found",
    }


def test_nvidia_smi_metadata_parses_all_requested_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent captured GPU operating-state columns from shifting silently."""
    monkeypatch.setattr(
        benchmark.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="550.54, NVIDIA L4, 00000000:00:04.0, 2040, 6251, 68.4, 55\n",
            stderr="",
        ),
    )

    assert benchmark._nvidia_smi_metadata() == {
        "status": "measured",
        "devices": [
            {
                "driver_version": "550.54",
                "name": "NVIDIA L4",
                "pci_bus_id": "00000000:00:04.0",
                "sm_clock_mhz": "2040",
                "memory_clock_mhz": "6251",
                "power_w": "68.4",
                "temperature_c": "55",
            }
        ],
    }


def test_isolated_case_record_marks_the_worker_as_process_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent a same-process case call from being published as a process-cold result."""
    observed_specifications: list[dict[str, object]] = []

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        """Echo the worker's process-isolation marker in its result."""
        specification = json.loads(command[-1])
        observed_specifications.append(specification)
        record = {"status": "measured", "process_isolated": specification["process_isolated"]}
        return SimpleNamespace(
            returncode=0, stdout=f"noise\n{benchmark._WORKER_RECORD_PREFIX}{json.dumps(record)}\n", stderr=""
        )

    monkeypatch.setattr(benchmark.subprocess, "run", run)

    record = benchmark._isolated_case_record(
        {
            "run_id": "run",
            "backend": "scipy",
            "validation": "full",
            "batch": 1,
            "workers": 2,
            "tasks": 2,
            "dtype_name": "float32",
            "seed": 320,
            "warmup": 0,
            "repetitions": 1,
        }
    )

    assert record == {"status": "measured", "process_isolated": True}
    assert observed_specifications[0]["process_isolated"] is True


def test_identity_expectations_validate_package_and_executed_backend() -> None:
    """Prevent a correctly timed row from being accepted under the wrong installation."""
    records = [
        {
            "record_type": "case",
            "backend": "public_cuda",
            "status": "measured",
            "implementation": "legacy_cuda",
            "versions": {"package": "0.0.6"},
        }
    ]
    matching = argparse.Namespace(expect_package_version="0.0.6", expect_implementation="legacy_cuda")
    mismatching = argparse.Namespace(expect_package_version="0.1.0.dev0", expect_implementation="triton")

    assert benchmark._identity_failures(records, matching) == []
    assert benchmark._identity_failures(records, mismatching) == [
        "expected package 0.1.0.dev0, observed ['0.0.6']",
        "expected implementation triton, observed ['legacy_cuda']",
    ]


def test_triton_expectation_accepts_rows_the_public_call_routes_to_the_host() -> None:
    """A small batch solved on the host by design satisfies a Triton expectation; the fallback never does."""
    expect_triton = argparse.Namespace(expect_package_version=None, expect_implementation="triton")
    expect_legacy = argparse.Namespace(expect_package_version=None, expect_implementation="legacy_cuda")
    kernel = _round_record("public_cuda", 0, 2.0)
    host_routed = {**kernel, "implementation": "scipy_host_routed"}
    fallback = {**kernel, "implementation": "scipy_fallback"}

    assert benchmark._identity_failures([host_routed], expect_triton) == []
    assert benchmark._identity_failures([host_routed, kernel], expect_triton) == []
    assert benchmark._identity_failures([host_routed, fallback], expect_triton) == [
        "expected implementation triton, observed ['scipy_fallback']"
    ]
    assert benchmark._identity_failures([host_routed], expect_legacy) == [
        "expected implementation legacy_cuda, observed ['scipy_host_routed']"
    ]
    assert benchmark._identity_failures([], expect_triton) == ["expected implementation triton, observed []"]


@pytest.mark.parametrize(
    ("implementation", "complete"),
    [
        pytest.param("triton", True, id="kernel"),
        pytest.param("scipy_host_routed", True, id="host-routed"),
        pytest.param("scipy_fallback", False, id="scipy-fallback"),
    ],
)
def test_case_is_complete_accepts_deliberate_host_routing_but_not_the_fallback(
    implementation: str, complete: bool
) -> None:
    """The package's own small-batch route is complete evidence of the public call; missing Triton is not."""
    record = {
        **_round_record("public_cuda", 0, 2.0),
        "implementation": implementation,
        "acceptance_eligible": implementation == "triton",
    }

    assert benchmark._case_is_complete(record) is complete


def _main_arguments(output: Path, **overrides: Any) -> argparse.Namespace:
    """Build a one-round run of the batch-2, 3 x 4 case for driving ``main`` with faked workers."""
    options: dict[str, Any] = {
        "backends": ["scipy", "public_cuda"],
        "workers": 3,
        "tasks": [4],
        "batches": [2],
        "dtypes": ["float32"],
        "validation_modes": ["full"],
        "seed": 320,
        "warmup": 0,
        "repetitions": 1,
        "output": output,
        "process_rounds": 1,
        "backend_order": "forward",
        "allow_incomplete": False,
        "expect_package_version": None,
        "expect_implementation": None,
        "label": "current",
        "worker_case": None,
    }
    return argparse.Namespace(**{**options, **overrides})


def _fake_main_environment(monkeypatch: pytest.MonkeyPatch, public_cuda_record: dict[str, Any]) -> None:
    """Pretend an L4 is visible and answer every worker with a SciPy round or the given public-call record."""
    _visible_gpu(monkeypatch, (8, 9), "NVIDIA L4")
    monkeypatch.setattr(benchmark, "_run_metadata", dict)
    monkeypatch.setattr(benchmark, "_nvidia_smi_metadata", dict)
    monkeypatch.setattr(
        benchmark,
        "_isolated_case_record",
        lambda specification: (
            {**_round_record("scipy", 0, 10.0), "acceptance_eligible": False}
            if specification["backend"] == "scipy"
            else dict(public_cuda_record)
        ),
    )


@pytest.mark.parametrize(
    ("implementation", "outcome", "statuses"),
    [
        pytest.param("scipy_host_routed", contextlib.nullcontext(), ["measured", "measured"], id="host-routed"),
        pytest.param(
            "scipy_fallback",
            pytest.raises(SystemExit, match="1"),
            ["measured", "measured", "identity_failed"],
            id="scipy-fallback",
        ),
    ],
)
def test_main_accepts_a_triton_expectation_for_batches_routed_to_the_host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    implementation: str,
    outcome: contextlib.AbstractContextManager[Any],
    statuses: list[str],
) -> None:
    """``make benchmark`` expects Triton, so a small-batch run must pass while a real fallback still fails."""
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr(benchmark, "_arguments", lambda: _main_arguments(output, expect_implementation="triton"))
    public_cuda = {**_round_record("public_cuda", 0, 12.0), "implementation": implementation}
    _fake_main_environment(monkeypatch, {**public_cuda, "acceptance_eligible": False})

    with outcome:
        benchmark.main()

    assert [json.loads(line)["status"] for line in output.read_text().splitlines()] == statuses
    printed = capsys.readouterr().out
    assert f"public_cuda/{implementation}" in printed
    assert "withheld" in printed


@pytest.mark.parametrize(
    "failed_case",
    [
        pytest.param({"status": "parity_failed", "parity": {"exact": False}}, id="measurement-worker"),
        pytest.param(
            {"status": "worker_failed", "priming_status": "parity_failed", "parity": {"exact": False}},
            id="priming-worker",
        ),
    ],
)
def test_allow_incomplete_never_waives_a_parity_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failed_case: dict[str, Any],
) -> None:
    """A diagnostic run may tolerate missing rows, but a wrong assignment always fails the command."""
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr(benchmark, "_arguments", lambda: _main_arguments(output, allow_incomplete=True))
    failed = {**_unmeasured_round("public_cuda", 0, failed_case["status"]), **failed_case}
    _fake_main_environment(monkeypatch, {**failed, "acceptance_eligible": False})

    with pytest.raises(SystemExit, match="1"):
        benchmark.main()

    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["status"] for record in written] == ["measured", failed_case["status"]]
    assert {record["acceptance_exclusion"] for record in written} == {"diagnostic_allow_incomplete"}
    assert "--allow-incomplete does not waive" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("failure_call", "expected_result_call"),
    [
        pytest.param(2, "warmup:0", id="warmup"),
        pytest.param(3, "timed:0", id="timed"),
    ],
)
def test_case_record_rejects_mismatch_after_cold_call(
    monkeypatch: pytest.MonkeyPatch,
    failure_call: int,
    expected_result_call: str,
) -> None:
    """Prevent a correct cold result from hiding a later nondeterministic solver failure."""
    calls = 0

    def operation(cost: torch.Tensor) -> torch.Tensor:
        """Return one deliberately corrupted assignment at the selected call."""
        nonlocal calls
        calls += 1
        result = benchmark._scipy_oracle(cost)
        if calls == failure_call:
            result = result.clone()
            result[0, 0] = (result[0, 0] + 1) % cost.shape[2]
        return result

    monkeypatch.setattr(benchmark, "_backend_callable", lambda _backend, _validation: operation)
    monkeypatch.setattr(benchmark, "_device_metadata", lambda *_args: {"type": "cpu"})

    record = benchmark._case_record(
        run_id="test-run",
        backend="scipy",
        validation="full",
        batch=1,
        workers=3,
        tasks=5,
        dtype_name="float32",
        seed=32,
        warmup=1,
        repetitions=1,
    )

    assert record["status"] == "parity_failed"
    assert record["acceptance_eligible"] is False
    assert record["parity"] == {"oracle": "scipy_promoted", "exact": False}
    assert record["diagnostics"]["result_call"] == expected_result_call
    assert record["diagnostics"]["mismatched_batch_indices"] == [0]
    assert record["diagnostics"]["expected_objectives"] != record["diagnostics"]["actual_objectives"]


def test_case_record_rejects_correct_values_with_wrong_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent exact-valued int32 indices from satisfying the int64 assignment contract."""

    def operation(cost: torch.Tensor) -> torch.Tensor:
        """Return correct indices with the contractually wrong integer dtype."""
        return benchmark._scipy_oracle(cost).to(torch.int32)

    monkeypatch.setattr(benchmark, "_backend_callable", lambda _backend, _validation: operation)
    monkeypatch.setattr(benchmark, "_device_metadata", lambda *_args: {"type": "cpu"})

    record = benchmark._case_record(
        run_id="test-run",
        backend="scipy",
        validation="full",
        batch=1,
        workers=3,
        tasks=5,
        dtype_name="float32",
        seed=32,
        warmup=0,
        repetitions=1,
    )

    assert record["status"] == "parity_failed"
    assert record["diagnostics"]["contract_violations"] == ["dtype"]


@pytest.mark.parametrize(
    ("workers", "tasks", "validation"),
    [pytest.param(3, 2, "full", id="tall-full"), pytest.param(2, 3, "off", id="wide-off")],
)
def test_public_indices_case_matches_scipy(
    monkeypatch: pytest.MonkeyPatch, workers: int, tasks: int, validation: str
) -> None:
    """Check cold, warmup, and timed calls against SciPy using the actual public CPU solver."""
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)

    record = benchmark._case_record(
        run_id="test-run",
        backend="public_indices",
        validation=validation,
        batch=2,
        workers=workers,
        tasks=tasks,
        dtype_name="float32",
        seed=320,
        warmup=1,
        repetitions=1,
    )

    assert record["status"] == "measured"
    assert record["backend"] == "public_indices"
    assert record["validation_mode"] == validation
    assert record["parity"] == {"oracle": "scipy_promoted", "exact": True}
    assert record["timing"]["kernel_ms"]["status"] == "unavailable"
    assert "pair" in record["timing"]["kernel_ms"]["reason"]


@pytest.mark.parametrize(
    ("rows", "cols", "violation"),
    [
        pytest.param(torch.tensor([[2, 0]]), torch.tensor([[1, 0]]), "rows_order", id="unsorted"),
        pytest.param(torch.tensor([[0, 0]]), torch.tensor([[0, 1]]), "rows_order", id="duplicate-row"),
        pytest.param(torch.tensor([[0, 3]]), torch.tensor([[0, 1]]), "rows_range", id="out-of-range-row"),
        pytest.param(torch.tensor([[0, 2]]), torch.tensor([[0, -1]]), "cols_range", id="out-of-range-column"),
        pytest.param(torch.tensor([[0, 2]], dtype=torch.int32), torch.tensor([[0, 1]]), "rows_dtype", id="dtype"),
        pytest.param(torch.tensor([[0, 2]]), torch.tensor([0, 1]), "cols_shape", id="shape"),
        pytest.param(
            torch.tensor([[0, 2]]), torch.empty((1, 2), dtype=torch.long, device="meta"), "cols_device", id="device"
        ),
        pytest.param(torch.tensor([[0, 2]]), torch.tensor([[1, 0]]), None, id="wrong-columns"),
    ],
)
def test_public_indices_parity_rejects_invalid_pairs(
    rows: torch.Tensor, cols: torch.Tensor, violation: str | None
) -> None:
    """Distinguish a broken pair contract from different but structurally valid assignments."""
    cost = torch.tensor([[[1.0, 9.0], [8.0, 8.0], [9.0, 1.0]]])

    record = benchmark._parity_failure_record(
        base={"backend": "public_indices"},
        cost=cost,
        expected=benchmark._scipy_oracle(cost),
        actual=(rows, cols),
        result_call="timed:0",
        expected_device=cost.device,
    )

    assert record is not None
    assert record["status"] == "parity_failed"
    assert record["acceptance_eligible"] is False
    diagnostics = record["diagnostics"]
    assert diagnostics["result_call"] == "timed:0"
    assert diagnostics["contract_violations"] == ([violation] if violation else [])
    assert diagnostics.get("first_mismatch") == (
        {"batch_index": 0, "expected_assignment": [0, -1, 1], "actual_assignment": [1, -1, 0]}
        if violation is None
        else None
    )


def test_public_indices_kernel_timing_skips_map_only_launches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip kernel timing even when a loaded Triton map solver can run."""
    monkeypatch.setitem(
        sys.modules,
        "torch_linear_assignment._triton",
        SimpleNamespace(_solve=lambda *_args: pytest.fail("map kernel must not launch")),
    )

    timing = benchmark._kernel_event_timing(
        SimpleNamespace(is_cuda=True),
        "triton",
        1,
        torch.tensor([[0]]),
        backend="public_indices",
    )

    assert timing["status"] == "unavailable"
    assert "pair" in timing["reason"]


def test_emit_saves_jsonl_without_printing_raw_records(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prevent machine-readable evidence from replacing the human-readable console table."""
    output = tmp_path / "nested" / "results.jsonl"
    output.parent.mkdir()
    records = [
        {"status": "backend_unavailable", "backend": "legacy_cuda"},
        {"status": "measured", "backend": "triton"},
    ]

    for record in records:
        benchmark._emit(record, output)

    assert capsys.readouterr().out == ""
    assert [json.loads(line) for line in output.read_text().splitlines()] == records


def test_format_table_labels_timings_and_parity() -> None:
    """Prevent compact output from presenting latency without backend or parity context."""
    records = [
        {
            "run_label": "development-triton",
            "backend": "triton",
            "validation_mode": "full",
            "input_dtype": "float32",
            "shape": {"batch": 16, "workers": 300, "tasks": 600},
            "status": "measured",
            "timing": {"warm_ms": {"median": 12.3456, "p95": 13.4567}},
            "parity": {"exact": True},
        },
        {
            "run_label": "development-triton",
            "backend": "triton",
            "validation_mode": "full",
            "input_dtype": "float32",
            "shape": {"batch": 624, "workers": 300, "tasks": 600},
            "status": "parity_failed",
            "parity": {"exact": False},
        },
    ]

    table = benchmark._format_table(records)

    header, measured, failed = table.splitlines()
    assert all(label in header for label in ("run", "backend", "validation", "dtype"))
    assert measured.split()[0:5] == ["development-triton", "triton", "full", "float32", "16"]
    assert "300 x 600" in measured
    assert "measured" in measured
    assert "12.3" in measured
    assert "624" in table
    assert "parity_failed" in failed
    assert table.count("yes") == 1
    assert table.count("no") == 1


def test_default_output_path_includes_run_id() -> None:
    """Prevent default benchmark runs from overwriting evidence from another run."""
    assert benchmark._output_path(None, "2026-08-19T11-24-00Z") == Path("benchmark-results-2026-08-19T11-24-00Z.jsonl")
    assert benchmark._output_path(Path("custom.jsonl"), "ignored") == Path("custom.jsonl")


def test_main_writes_default_jsonl_for_gpu_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prevent a default invocation from losing its structured no-GPU evidence."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        benchmark,
        "_arguments",
        lambda: argparse.Namespace(
            output=None,
            backends=["scipy", "public_cuda"],
            label=None,
            allow_incomplete=False,
            worker_case=None,
        ),
    )
    monkeypatch.setattr(benchmark.time, "strftime", lambda *_args: "2026-08-19T11-24-00Z")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(SystemExit, match="1"):
        benchmark.main()

    output = tmp_path / "benchmark-results-2026-08-19T11-24-00Z.jsonl"
    record = json.loads(output.read_text())
    assert record["status"] == "gpu_skipped"
    assert record["acceptance_eligible"] is False
    assert f"JSONL results: {output}" in capsys.readouterr().out


def test_main_allows_an_explicit_diagnostic_gpu_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep CPU-only CI diagnostic while requiring an explicit non-acceptance opt-out."""
    output = tmp_path / "skip.jsonl"
    monkeypatch.setattr(
        benchmark,
        "_arguments",
        lambda: argparse.Namespace(
            output=output,
            backends=["scipy", "public_cuda"],
            label=None,
            allow_incomplete=True,
            worker_case=None,
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    benchmark.main()

    assert json.loads(output.read_text())["status"] == "gpu_skipped"


def _visible_gpu(monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], name: str = "Tesla T4") -> None:
    """Pretend one CUDA device with the given name and compute capability is visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device=None: name)


@pytest.mark.parametrize(
    ("backends", "expected_implementation", "capability", "skipped"),
    [
        pytest.param(["scipy", "triton"], None, (7, 5), True, id="triton-backend-below-8.0"),
        pytest.param(["scipy", "public_cuda"], "triton", (7, 5), True, id="expected-triton-below-8.0"),
        pytest.param(["scipy", "public_cuda"], None, (7, 5), False, id="legacy-or-fallback-run-below-8.0"),
        pytest.param(["scipy", "public_cuda", "triton"], "triton", (8, 0), False, id="supported-8.0"),
    ],
)
def test_triton_ineligibility_skips_only_runs_that_need_a_supported_gpu(
    monkeypatch: pytest.MonkeyPatch,
    backends: list[str],
    expected_implementation: str | None,
    capability: tuple[int, int],
    skipped: bool,
) -> None:
    """Skip Triton evidence below compute capability 8.0, but keep legacy and fallback runs measurable."""
    _visible_gpu(monkeypatch, capability)
    arguments = argparse.Namespace(backends=backends, expect_implementation=expected_implementation)

    reason = benchmark._triton_ineligibility(arguments)

    if skipped:
        assert reason is not None
        assert "Tesla T4 (cuda:0) has compute capability 7.5" in reason
        assert "requires 8.0 or newer" in reason
    else:
        assert reason is None


def test_main_skips_an_ineligible_gpu_before_any_case_and_lists_the_limitation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A T4 must not spend minutes measuring cases that can never count as Triton evidence."""
    output = tmp_path / "ineligible.jsonl"
    monkeypatch.setattr(
        benchmark,
        "_arguments",
        lambda: argparse.Namespace(
            output=output,
            backends=["scipy", "public_cuda", "triton"],
            expect_implementation="triton",
            label=None,
            allow_incomplete=False,
            worker_case=None,
        ),
    )
    _visible_gpu(monkeypatch, (7, 5))

    def unexpected_case(_specification: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("no case may run on an ineligible GPU")

    monkeypatch.setattr(benchmark, "_isolated_case_record", unexpected_case)

    with pytest.raises(SystemExit, match="1"):
        benchmark.main()

    record = json.loads(output.read_text())
    assert record["status"] == "gpu_ineligible"
    assert record["acceptance_eligible"] is False
    assert "compute capability 7.5" in record["details"][0]
    printed = capsys.readouterr().out
    assert "gpu_ineligible" in printed
    assert f"Limitations:\n- {record['details'][0]}" in printed


def test_main_invalidates_every_case_in_an_allow_incomplete_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prevent one successful row from escaping a diagnostic-only mixed run."""
    output = tmp_path / "diagnostic.jsonl"
    arguments = argparse.Namespace(
        backends=["public_cuda"],
        workers=2,
        tasks=[2, 3],
        batches=[1],
        dtypes=["float32"],
        validation_modes=["full"],
        seed=320,
        warmup=0,
        repetitions=1,
        output=output,
        process_rounds=1,
        backend_order="alternate",
        allow_incomplete=True,
        expect_package_version=None,
        expect_implementation=None,
        label=None,
        worker_case=None,
    )
    records = iter(
        [
            {
                "record_type": "case",
                "status": "measured",
                "backend": "public_cuda",
                "acceptance_eligible": True,
            },
            {
                "record_type": "case",
                "status": "worker_failed",
                "backend": "public_cuda",
                "acceptance_eligible": False,
            },
        ]
    )
    monkeypatch.setattr(benchmark, "_arguments", lambda: arguments)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(benchmark, "_run_metadata", dict)
    monkeypatch.setattr(benchmark, "_nvidia_smi_metadata", dict)
    monkeypatch.setattr(benchmark, "_isolated_case_record", lambda _specification: next(records))

    benchmark.main()

    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(written) == 2
    assert {record["acceptance_eligible"] for record in written} == {False}
    assert {record["acceptance_exclusion"] for record in written} == {"diagnostic_allow_incomplete"}


@pytest.mark.parametrize("status", ["backend_unavailable", "oom", "worker_failed", "worker_timeout"])
def test_main_exits_nonzero_for_every_incomplete_requested_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: str,
) -> None:
    """Prevent missing requested GPU work from producing a successful benchmark command."""
    output = tmp_path / f"{status}.jsonl"
    arguments = argparse.Namespace(
        backends=["public_cuda"],
        workers=2,
        tasks=[2],
        batches=[1],
        dtypes=["float32"],
        validation_modes=["full"],
        seed=320,
        warmup=0,
        repetitions=1,
        output=output,
        process_rounds=1,
        backend_order="alternate",
        allow_incomplete=False,
        expect_package_version=None,
        expect_implementation=None,
        label=None,
        worker_case=None,
    )
    monkeypatch.setattr(benchmark, "_arguments", lambda: arguments)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(benchmark, "_run_metadata", dict)
    monkeypatch.setattr(benchmark, "_nvidia_smi_metadata", dict)
    monkeypatch.setattr(
        benchmark,
        "_isolated_case_record",
        lambda _specification: {"record_type": "case", "status": status, "acceptance_eligible": False},
    )

    with pytest.raises(SystemExit, match="1"):
        benchmark.main()

    assert json.loads(output.read_text())["status"] == status


def test_main_exits_nonzero_after_parity_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prevent parity-failed JSONL evidence from producing a successful validation command."""
    output = tmp_path / "results.jsonl"
    arguments = argparse.Namespace(
        backends=["triton"],
        workers=2,
        tasks=[2],
        batches=[1],
        dtypes=["float32"],
        validation_modes=["full"],
        seed=32,
        warmup=0,
        repetitions=1,
        output=output,
        process_rounds=1,
        backend_order="alternate",
        allow_incomplete=False,
        expect_package_version=None,
        expect_implementation=None,
        label=None,
        worker_case=None,
    )
    monkeypatch.setattr(benchmark, "_arguments", lambda: arguments)
    _visible_gpu(monkeypatch, (8, 9), "NVIDIA L4")
    monkeypatch.setattr(
        benchmark,
        "_isolated_case_record",
        lambda _specification: {"status": "parity_failed", "acceptance_eligible": False},
    )
    monkeypatch.setattr(benchmark, "_run_metadata", dict)
    monkeypatch.setattr(benchmark, "_nvidia_smi_metadata", dict)

    with pytest.raises(SystemExit, match="1"):
        benchmark.main()

    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert written[0]["status"] == "parity_failed"
    assert written[0]["acceptance_eligible"] is False
    assert written[0]["run_metadata"] == {"gpu_state_end": {}}
    stdout = capsys.readouterr().out
    assert "status        " in stdout
    assert "parity_failed" in stdout
    assert "exact parity" in stdout
    assert f"JSONL results: {output.resolve()}" in stdout


@pytest.mark.parametrize(
    ("total", "first", "lines"),
    [
        pytest.param(36, 2, 18, id="wide-two-rounds"),
        pytest.param(37, 2, 19, id="partial-final-interval"),
        pytest.param(7, 1, 7, id="short-run"),
    ],
)
def test_nonterminal_progress_writes_bounded_completion_lines(
    capsys: pytest.CaptureFixture[str], total: int, first: int, lines: int
) -> None:
    """Capture real stderr milestones through completion without terminal control characters."""
    cases = [(0, "scipy", "full", 1, 2, 2, "float32")] * total

    assert list(benchmark._benchmark_progress(cases, interactive=False)) == cases

    output = capsys.readouterr().err
    expected_counts = [*range(first, total, first), total]
    assert "\r" not in output
    assert output.count("\n") == lines
    assert output.splitlines() == [f"Benchmark cases: {completed}/{total}" for completed in expected_counts]


def test_count_cases_prints_matrix_length_without_cuda_or_output_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The count-only CLI can inspect a CUDA workload without touching the GPU or creating files."""
    output = tmp_path / "results" / "count.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--count-cases",
            "--preset=wide",
            "--backends=public_cuda,triton",
            "--validation-modes=full,off",
            "--dtypes=float32",
            "--process-rounds=2",
            f"--output={output}",
        ],
    )

    def unexpected_work() -> None:
        pytest.fail("count mode touched CUDA or collected machine metadata")

    monkeypatch.setattr(benchmark.torch.cuda, "is_available", unexpected_work)
    monkeypatch.setattr(benchmark, "_run_metadata", unexpected_work)
    expected = len(benchmark._case_matrix(benchmark._arguments()))

    benchmark.main()

    assert capsys.readouterr() == (f"{expected}\n", "")
    assert not output.parent.exists()


def test_main_tracks_the_complete_case_matrix_with_one_progress_bar(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prevent progress reporting from omitting cases or nesting noisy bars."""
    arguments = argparse.Namespace(
        backends=["scipy", "triton"],
        workers=2,
        tasks=[2, 3],
        batches=[1, 4],
        dtypes=["float32", "float64"],
        validation_modes=["full", "off"],
        seed=32,
        warmup=0,
        repetitions=1,
        output=tmp_path / "results.jsonl",
        process_rounds=1,
        worker_timeout_seconds=37.5,
        backend_order="alternate",
        allow_incomplete=False,
        expect_package_version=None,
        expect_implementation=None,
        label=None,
        worker_case=None,
    )
    progress_calls: list[tuple[list[tuple[int, str, str, int, int, int, str]], dict[str, str]]] = []

    def track_progress(
        cases: list[tuple[int, str, str, int, int, int, str]],
        **options: str,
    ) -> list[tuple[int, str, str, int, int, int, str]]:
        """Capture one materialized case matrix passed to the progress wrapper."""
        materialized = list(cases)
        progress_calls.append((materialized, options))
        return materialized

    monkeypatch.setattr(benchmark, "tqdm", track_progress)
    monkeypatch.setattr(benchmark.sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(benchmark, "_arguments", lambda: arguments)
    _visible_gpu(monkeypatch, (8, 9), "NVIDIA L4")
    worker_specifications: list[dict[str, object]] = []

    def isolated_case_record(specification: dict[str, object]) -> dict[str, object]:
        """Capture the main-process timeout before returning a complete test row."""
        worker_specifications.append(specification)
        return {"status": "measured", "acceptance_eligible": True}

    monkeypatch.setattr(benchmark, "_isolated_case_record", isolated_case_record)
    monkeypatch.setattr(benchmark, "_run_metadata", dict)
    monkeypatch.setattr(benchmark, "_nvidia_smi_metadata", dict)
    monkeypatch.setattr(benchmark, "_attach_cpu_speedups", lambda _records: None)
    monkeypatch.setattr(benchmark, "_emit", lambda _record, _output: None)
    monkeypatch.setattr(benchmark, "_print_summary", lambda _records, _output: None)

    benchmark.main()

    assert len(progress_calls) == 1
    cases, options = progress_calls[0]
    assert len(cases) == 24
    assert cases[0] == (0, "scipy", "full", 1, 2, 2, "float32")
    assert cases[-1] == (0, "triton", "off", 4, 2, 3, "float64")
    assert options == {"desc": "Benchmark cases", "unit": "case"}
    assert {specification["worker_timeout_seconds"] for specification in worker_specifications} == {37.5}


def test_revision_ab_workloads_match_the_benchmark_presets() -> None:
    """The A/B tool defines the gated workloads itself, so a preset edited here must be edited there too."""
    path = Path(__file__).parents[1] / "revision_ab.py"
    spec = importlib.util.spec_from_file_location("torch_linear_assignment_revision_ab_pin", path)
    assert spec is not None and spec.loader is not None
    revision_ab = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = revision_ab
    spec.loader.exec_module(revision_ab)
    for preset, shapes in revision_ab.PRESET_SHAPES.items():
        assert set(benchmark._PRESETS[preset]) == set(shapes), preset


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("make") is None,
    reason="drives the Makefile through POSIX shell stubs and needs make",
)
@pytest.mark.parametrize(
    ("system", "override", "installs"),
    [
        pytest.param("Darwin", None, False, id="macos-refused"),
        pytest.param("MINGW64_NT-10.0", None, False, id="windows-shell-refused"),
        pytest.param("Darwin", "1", True, id="macos-explicit-override"),
        pytest.param("Linux", None, True, id="linux-unchanged"),
    ],
)
def test_install_rfdetr_refuses_other_platforms_before_installing_anything(
    tmp_path: Path, system: str, override: str | None, installs: bool
) -> None:
    """The unmarked rfdetr and torchvision pins can replace a local torch build, so only Linux installs by default."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    calls = tmp_path / "python-calls.log"
    (stubs / "uname").write_text(f"#!/bin/sh\necho {system}\n", encoding="utf-8")
    # The interpreter stub records its arguments and fails, so no real installation can ever run.
    (stubs / "python-stub").write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\nexit 1\n', encoding="utf-8")
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    inherited = {"MAKEFLAGS", "MFLAGS", "MAKELEVEL", "RFDETR_ANY_PLATFORM"}
    environment = {name: value for name, value in os.environ.items() if name not in inherited}
    environment["PATH"] = f"{stubs}{os.pathsep}{environment.get('PATH', '')}"
    command = ["make", "-C", str(Path(__file__).parents[2]), "install-rfdetr", f"PYTHON={stubs / 'python-stub'}"]
    if override is not None:
        command.append(f"RFDETR_ANY_PLATFORM={override}")

    completed = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60, check=False)

    assert completed.returncode != 0
    if installs:
        assert calls.read_text(encoding="utf-8").splitlines()[0] == "-m pip install -e . --no-build-isolation"
        assert "RFDETR_ANY_PLATFORM=1" not in completed.stderr
    else:
        assert not calls.exists()
        assert f"not Linux ({system})" in completed.stderr
        assert "RFDETR_ANY_PLATFORM=1" in completed.stderr
