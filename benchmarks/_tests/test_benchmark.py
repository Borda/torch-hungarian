"""Regression tests for benchmark correctness gates and replay diagnostics."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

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


def test_source_metadata_accepts_revision_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the revision a runner passes for a checkout without a .git directory."""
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

    assert source["benchmark_git_revision"] == "copied-run-revision"
    assert source["benchmark_git_dirty"] == "clean"


@patch.dict(os.environ, {"TLA_BENCHMARK_GIT_REVISION": "runner-revision"})
def test_source_metadata_reads_git_from_measured_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the benchmark script hash separate from the measured checkout's Git identity."""
    script = Path(benchmark.__file__).resolve()
    monkeypatch.setenv("TLA_BENCHMARK_CHECKOUT", str(tmp_path))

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
@patch.object(assignment_module, "_warn_cuda_fallback", lambda: None)
def test_public_attribution_follows_shape_dispatch(monkeypatch, batch, triton_usable, expected, backend):
    """Tell deliberate host routing from kernel execution and from the fallback even when Triton is loaded."""
    monkeypatch.setattr(assignment_module, "_cuda_uses_triton", lambda _cost: triton_usable)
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


def test_default_arguments_keep_the_single_worker_cross_product(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent the preset option from changing the default workload."""
    monkeypatch.setattr(sys, "argv", ["benchmark.py"])

    arguments = benchmark._arguments()

    assert list(benchmark._PRESETS[arguments.preset]) == [
        (batch, 300, tasks) for batch in (16, 50, 208, 624) for tasks in (100, 300, 600)
    ]


def _round_record(backend: str, process_round: int, warm: float) -> dict[str, Any]:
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
        "parity": {"exact": True},
    }


def _unmeasured_round(backend: str, process_round: int, status: str) -> dict[str, Any]:
    """Build the status row a failed or timed-out worker leaves for one round of the batch-2 case."""
    record = _round_record(backend, process_round, 0.0)
    for name in ("implementation", "input_sha256", "process_statistics", "timing", "parity"):
        del record[name]
    return {**record, "status": status}


@pytest.mark.parametrize(
    ("gpu_rounds", "speedup", "parity"),
    [pytest.param(3, "10.0x", "yes", id="every-round"), pytest.param(2, "-", "-", id="missing-round")],
)
def test_summary_prints_one_row_of_medians_per_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gpu_rounds: int, speedup: str, parity: str
) -> None:
    """Fold each case's rounds into one row, and claim parity and a speedup only over every required round."""
    records = [
        *(_round_record("scipy", index, warm) for index, warm in enumerate([30.0, 10.0, 20.0])),
        *(_round_record("public_cuda", index, warm) for index, warm in enumerate([2.0, 1.0, 4.0][:gpu_rounds])),
    ]
    benchmark._attach_process_statistics(records, required_rounds=3)

    benchmark._print_summary(records, tmp_path / "results.jsonl")

    header, scipy_row, gpu_row = capsys.readouterr().out.split("\n\n")[0].splitlines()
    assert scipy_row[header.index("warm median ms") :].split()[0] == "20.0"
    assert scipy_row[header.index("warm p95 ms") :].split()[0] == "30.0"
    assert gpu_row[header.index("CPU/GPU warm") :].split()[0] == speedup
    assert gpu_row[header.index("exact parity") :].split()[0] == parity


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
    assert (
        record["timing"]["cold_method"] == "fresh_process_first_scipy_solver_call_after_package_import_and_input_setup"
    )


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
    """Build a one-round run of the ``one`` preset for driving ``main`` with faked workers."""
    options: dict[str, Any] = {
        "backends": ["scipy", "public_cuda"],
        "preset": "one",
        "dtypes": ["float32"],
        "validation_modes": ["full"],
        "warmup": 0,
        "repetitions": 1,
        "output": output,
        "process_rounds": 1,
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


@patch.dict(benchmark._PRESETS, {"one": ((2, 3, 4),)})
def test_allow_incomplete_never_waives_a_parity_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A diagnostic run may tolerate missing rows, but a wrong assignment always fails the command."""
    output = tmp_path / "results.jsonl"
    monkeypatch.setattr(benchmark, "_arguments", lambda: _main_arguments(output, allow_incomplete=True))
    failed = {**_unmeasured_round("public_cuda", 0, "parity_failed"), "parity": {"exact": False}}
    _fake_main_environment(monkeypatch, {**failed, "acceptance_eligible": False})

    with pytest.raises(SystemExit, match="1"):
        benchmark.main()

    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["status"] for record in written] == ["measured", "parity_failed"]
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
@patch.object(torch.Tensor, "cuda", lambda tensor: tensor)
def test_public_indices_case_matches_scipy(workers: int, tasks: int, validation: str) -> None:
    """Check cold, warmup, and timed calls against SciPy using the actual public CPU solver."""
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
    assert diagnostics.get("mismatched_batch_indices") == ([0] if violation is None else None)


def _visible_gpu(monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], name: str = "Tesla T4") -> None:
    """Pretend one CUDA device with the given name and compute capability is visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device=None: name)


@pytest.mark.parametrize("status", ["backend_unavailable", "oom", "worker_failed", "worker_timeout"])
@patch.dict(benchmark._PRESETS, {"one": ((1, 2, 2),)})
def test_main_exits_nonzero_for_every_incomplete_requested_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: str,
) -> None:
    """Prevent missing requested GPU work from producing a successful benchmark command."""
    output = tmp_path / f"{status}.jsonl"
    arguments = argparse.Namespace(
        backends=["public_cuda"],
        preset="one",
        dtypes=["float32"],
        validation_modes=["full"],
        warmup=0,
        repetitions=1,
        output=output,
        process_rounds=1,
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


@patch.dict(benchmark._PRESETS, {"one": ((1, 2, 2),)})
def test_main_exits_nonzero_after_parity_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prevent parity-failed JSONL evidence from producing a successful validation command."""
    output = tmp_path / "results.jsonl"
    arguments = argparse.Namespace(
        backends=["triton"],
        preset="one",
        dtypes=["float32"],
        validation_modes=["full"],
        warmup=0,
        repetitions=1,
        output=output,
        process_rounds=1,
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
