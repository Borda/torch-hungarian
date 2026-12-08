"""Tests for the same-session revision comparison; none needs a GPU."""

import importlib.util
import json
import os
import statistics
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest


def _load_module(module_name: str = "torch_linear_assignment_revision_ab") -> ModuleType:
    """Load the standalone comparison script by path; it is a CLI, not an importable test module."""
    path = Path(__file__).parents[1] / "revision_ab.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


ab = _load_module()

REFERENCE = "a" * 40
CANDIDATE = "b" * 40
ROUNDS = 3


def _record(
    repo: Path,
    revision: str,
    shape: tuple[int, int, int],
    round_: int,
    median: float = 1.0,
    *,
    benchmark_path: Path | None = None,
    **changes,
) -> dict:
    """Build one benchmark record that passes every provenance check unless ``changes`` break one."""
    record = {
        "record_type": "case",
        "status": "measured",
        "run_label": ab.RUN_LABEL,
        "backend": "public_cuda",
        "validation_mode": "full",
        "input_dtype": "float32",
        "seed": 320,
        "input_sha256": "d" * 64,
        "measurement_scope": {
            "kind": "device_resident_solver_latency",
            "included": ["solver execution"],
            "excluded": ["input generation"],
        },
        "timing": {"warm_ms": {"warmup": 3, "n": 10, "timer": "wall_clock_plus_cuda_sync", "median": median}},
        "process_isolated": True,
        "implementation": "triton",
        "parity": {"exact": True},
        "process_round": round_,
        "shape": dict(zip(("batch", "workers", "tasks"), shape)),
        "run_metadata": {
            "source": {
                "benchmark_git_revision": revision,
                "benchmark_git_dirty": "clean",
                "benchmark_path": str(benchmark_path or repo / "benchmarks/benchmark.py"),
                "assignment_module_origin": str(repo / "src/torch_linear_assignment/assignment.py"),
            }
        },
        "process_statistics": {
            "status": "measured",
            "rounds": list(range(ROUNDS)),
            "warm_median_ms": {"median": median, "samples": [median] * ROUNDS},
        },
    }
    record.update(changes)
    return record


def _rounds_of(repo: Path, shape: tuple[int, int, int], medians: list[float], revision: str = REFERENCE) -> list[dict]:
    """Build every round of one shape the way the benchmark does: each row repeats the shape's aggregate."""
    rows = [_record(repo, revision, shape, round_, median) for round_, median in enumerate(medians)]
    aggregate = {"median": statistics.median(medians), "samples": list(medians)}
    for row in rows:
        row["process_statistics"]["warm_median_ms"] = dict(aggregate)
    return rows


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def _good_records(repo: Path, revision: str = REFERENCE) -> list[dict]:
    return [_record(repo, revision, (52, 300, tasks), round_) for tasks in (1, 2) for round_ in range(ROUNDS)]


def test_build_runs_repeats_the_reference_last() -> None:
    """The repeat closes the session, so it shows the drift over the whole comparison."""
    runs = ab.build_runs(REFERENCE, CANDIDATE)
    assert [run.label for run in runs] == ["reference", "candidate", "reference repeat"]
    assert [run.revision for run in runs] == [REFERENCE, CANDIDATE, REFERENCE]


def test_build_runs_places_extra_candidates_between_the_candidate_and_the_repeat() -> None:
    """Extra revisions share the session, each with its own label, and the repeat still closes it."""
    extras = ("c" * 40, "d" * 40)
    runs = ab.build_runs(REFERENCE, CANDIDATE, extras)
    assert [run.label for run in runs] == [
        "reference",
        "candidate",
        "candidate ccccccc",
        "candidate ddddddd",
        "reference repeat",
    ]
    assert [run.revision for run in runs] == [REFERENCE, CANDIDATE, *extras, REFERENCE]


def test_parse_arguments_splits_and_checks_extra_candidates() -> None:
    """Extra candidates must be full commits, like the main two."""
    arguments = ab.parse_arguments(
        [f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", f"--extra-candidates={'c' * 40},{'d' * 40}"]
    )
    assert arguments.extra_candidates == ("c" * 40, "d" * 40)
    with pytest.raises(SystemExit):
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", "--extra-candidates=abc"])


def test_validated_records_accepts_a_clean_complete_result(tmp_path: Path) -> None:
    """Every shape has all rounds from the expected checkout."""
    repo = tmp_path.resolve()
    path = _write(tmp_path / "ok.jsonl", _good_records(repo))
    assert len(ab.validated_records(path, REFERENCE, repo, ROUNDS)) == 6


@pytest.mark.parametrize(
    "change",
    [
        {"status": "failed"},
        {"run_label": "someone-else"},
        {"backend": "triton"},
        {"input_dtype": "float64"},
        {"process_isolated": False},
        {"implementation": "scipy"},
        {"parity": {"exact": False}},
        {"process_statistics": {"status": "measured", "rounds": [0, 1], "warm_median_ms": {"median": 1.0}}},
        {"process_statistics": {"status": "measured", "rounds": [0, 1, 2], "warm_median_ms": {"median": float("nan")}}},
    ],
)
def test_validated_records_rejects_a_record_that_is_not_a_clean_measurement(tmp_path: Path, change: dict) -> None:
    """A failed, foreign, inexact or incomplete record must not pass for evidence."""
    repo = tmp_path.resolve()
    records = _good_records(repo)
    records[0] = _record(repo, REFERENCE, (52, 300, 1), 0, **change)
    path = _write(tmp_path / "bad.jsonl", records)
    with pytest.raises(ValueError):
        ab.validated_records(path, REFERENCE, repo, ROUNDS)


def test_validated_records_rejects_other_revision_dirty_tree_and_foreign_import(tmp_path: Path) -> None:
    """Records must come from the requested commit, a clean checkout, and the package of that checkout."""
    repo = tmp_path.resolve()
    good = _good_records(repo)
    path = _write(tmp_path / "wrong-revision.jsonl", good)
    with pytest.raises(ValueError, match="revision"):
        ab.validated_records(path, CANDIDATE, repo, ROUNDS)

    dirty = _good_records(repo)
    dirty[0]["run_metadata"]["source"]["benchmark_git_dirty"] = "modified"
    with pytest.raises(ValueError, match="clean checkout"):
        ab.validated_records(_write(tmp_path / "dirty.jsonl", dirty), REFERENCE, repo, ROUNDS)

    foreign = _good_records(repo)
    foreign[0]["run_metadata"]["source"]["assignment_module_origin"] = "/usr/lib/site-packages/assignment.py"
    with pytest.raises(ValueError, match="package origin"):
        ab.validated_records(_write(tmp_path / "foreign.jsonl", foreign), REFERENCE, repo, ROUNDS)


def test_validated_records_rejects_missing_duplicate_and_empty_results(tmp_path: Path) -> None:
    """Every shape needs each round exactly once, and an empty file is no evidence."""
    repo = tmp_path.resolve()
    missing = _good_records(repo)[:-1]
    with pytest.raises(ValueError, match="lacks a round"):
        ab.validated_records(_write(tmp_path / "missing.jsonl", missing), REFERENCE, repo, ROUNDS)

    duplicate = _good_records(repo) + [_record(repo, REFERENCE, (52, 300, 1), 0)]
    with pytest.raises(ValueError, match="Duplicate"):
        ab.validated_records(_write(tmp_path / "duplicate.jsonl", duplicate), REFERENCE, repo, ROUNDS)

    with pytest.raises(ValueError, match="No records"):
        ab.validated_records(_write(tmp_path / "empty.jsonl", []), REFERENCE, repo, ROUNDS)


def test_compare_divides_by_the_reference_and_skips_unshared_shapes() -> None:
    """Ratios are candidate over reference per shape; a shape one revision lacks is reported, not compared."""
    reference = {(1, 300, 1): 2.0, (1, 300, 2): 4.0, (1, 300, 3): 1.0}
    candidate = {(1, 300, 1): 1.0, (1, 300, 2): 4.0}
    repeat = {(1, 300, 1): 2.2, (1, 300, 2): 4.0, (1, 300, 3): 1.0}
    comparison = ab.compare("rfdetr", reference, candidate, repeat)
    assert comparison.candidate == {(1, 300, 1): 0.5, (1, 300, 2): 1.0}
    assert comparison.repeat == {(1, 300, 1): pytest.approx(1.1), (1, 300, 2): 1.0}
    assert comparison.skipped == [(1, 300, 3)]
    report = ab.format_comparison(comparison, 0.90, 1.03)
    assert "Shapes measured by only one revision: 1 x 300 x 3" in report
    assert "INCOMPLETE: rfdetr" in report


def test_compare_rejects_disagreeing_passes() -> None:
    """The reference and its repeat measure one revision, so they must measure the same shapes."""
    with pytest.raises(ValueError, match="different shapes"):
        ab.compare("rfdetr", {(1, 1, 1): 1.0}, {(1, 1, 1): 1.0}, {(1, 1, 2): 1.0})


def test_compare_keeps_disjoint_workloads_as_an_incomplete_comparison() -> None:
    """Revisions that share no shape still produce a table that lists every shape and has no verdict."""
    comparison = ab.compare("rfdetr", {(1, 1, 1): 1.0}, {(1, 1, 2): 1.0}, {(1, 1, 1): 1.0})
    assert (comparison.candidate, comparison.repeat) == ({}, {})
    assert comparison.skipped == [(1, 1, 1), (1, 1, 2)]
    assert not ab.is_complete(comparison)
    report = ab.format_comparison(comparison, 0.90, 1.03)
    assert "Shapes measured by only one revision: 1 x 1 x 1, 1 x 1 x 2" in report
    assert report.splitlines()[-1] == "INCOMPLETE: rfdetr lacks full matched shape coverage"


def _comparison(preset: str, candidate: float, repeat: float = 1.0) -> object:
    """A comparison over the preset's complete workload, every shape at the same ratio."""
    shapes = sorted(ab.PRESET_SHAPES[preset])
    return ab.Comparison(preset, dict.fromkeys(shapes, candidate), dict.fromkeys(shapes, repeat), [])


def test_preset_workloads_have_the_documented_size() -> None:
    """The gated workloads are 18 RF-DETR shapes and 4 wide shapes."""
    assert {name: len(shapes) for name, shapes in ab.PRESET_SHAPES.items()} == {"rfdetr": 18, "wide": 4}
    assert tuple(ab.PRESET_SHAPES) == ab.PRESETS


@pytest.mark.parametrize("preset", ["rfdetr", "wide"])
def test_verdict_is_incomplete_when_every_pass_omits_the_same_shape(preset: str) -> None:
    """Reference, candidate and repeat agreeing on a subset is still a subset: no passing verdict."""
    shapes = sorted(ab.PRESET_SHAPES[preset])[:-1]
    ratios = dict.fromkeys(shapes, 0.5)
    comparison = ab.compare(preset, ratios, ratios, ratios)
    assert comparison.skipped == []
    assert ab.verdict(comparison, 0.90, 1.03).startswith("INCOMPLETE")
    assert "missing from it" in ab.format_comparison(comparison, 0.90, 1.03)


def test_verdict_is_incomplete_for_a_single_shape_and_for_shapes_outside_the_workload() -> None:
    """One shape cannot pass, and neither can a full workload that also carries a foreign shape."""
    one = {(52, 300, 1): 1.0}
    assert ab.verdict(ab.compare("rfdetr", one, {(52, 300, 1): 0.5}, one), 0.90, 1.03).startswith("INCOMPLETE")
    complete = _comparison("rfdetr", 0.5)
    extra = ab.Comparison("rfdetr", {**complete.candidate, (1, 1, 1): 0.5}, complete.repeat, [])
    assert ab.verdict(extra, 0.90, 1.03).startswith("INCOMPLETE")
    assert ab.verdict(ab.Comparison("other", {(1, 1, 1): 0.5}, {(1, 1, 1): 1.0}, []), 0.90, 1.03).startswith(
        "INCOMPLETE"
    )


def test_verdict_requires_a_gain_above_the_threshold_and_the_drift() -> None:
    """A 12% gain passes; a 7% gain misses the threshold; a gain no larger than the drift is not a gain."""
    assert ab.verdict(_comparison("rfdetr", 0.88), 0.90, 1.03).startswith("PASS")
    assert ab.verdict(_comparison("rfdetr", 0.93), 0.90, 1.03).startswith("FAIL")
    assert ab.verdict(_comparison("rfdetr", 0.88, repeat=1.15), 0.90, 1.03).startswith("FAIL")


@pytest.mark.parametrize(
    ("median", "worst", "expected"),
    [
        pytest.param(1.02, 1.02, "PASS", id="median-at-limit"),
        pytest.param(1.021, 1.021, "FAIL", id="median-above-limit"),
        pytest.param(0.9, 1.10, "PASS", id="peak-at-limit"),
        pytest.param(0.9, 1.101, "FAIL", id="peak-above-limit"),
    ],
)
def test_verdict_for_the_guard_preset_is_strict_on_the_median_and_loose_on_the_peak(
    median: float, worst: float, expected: str
) -> None:
    """Outside the gated preset the median and the worst shape each have their own limit."""
    complete = _comparison("wide", median)
    slowest = max(complete.candidate)
    comparison = ab.Comparison("wide", {**complete.candidate, slowest: worst}, complete.repeat, [])
    assert ab.verdict(comparison, 0.90, 1.10) == (
        f"{expected}: wide median ratio {median:.4f}, worst ratio {worst:.4f} (needs at most 1.0200 and 1.1000)"
    )


@pytest.mark.parametrize(
    ("median_guard", "expected"), [pytest.param(1.02, "FAIL", id="default"), pytest.param(1.025, "PASS", id="custom")]
)
def test_verdict_applies_given_median_guard(median_guard: float, expected: str) -> None:
    """The guard preset's median limit is the one passed in, not the default."""
    assert ab.verdict(_comparison("wide", 1.022), 0.90, 1.10, median_guard=median_guard).startswith(expected)


def test_parse_arguments_default_guard_limits() -> None:
    """The default limits allow a 2% median slowdown and a 10% peak, and each can be tuned."""
    commits = [f"--reference={REFERENCE}", f"--candidate={CANDIDATE}"]
    arguments = ab.parse_arguments(commits)
    assert (arguments.median_guard, arguments.guard) == (1.02, 1.10)
    assert ab.parse_arguments([*commits, "--median-guard=1.01"]).median_guard == 1.01


def test_format_comparison_lists_shapes_summary_and_verdict() -> None:
    """The text a reader sees names every shape, the median, the worst ratio and the verdict."""
    text = ab.format_comparison(_comparison("rfdetr", 0.88), 0.90, 1.03)
    assert "52 x 300 x 2" in text and "624 x 300 x 30" in text
    assert "median" in text and "worst" in text
    assert text.splitlines()[-1] == (
        "PASS: rfdetr median ratio 0.8800 (gain 12.00%, needs at most 0.9000 and more than the drift 0.00%)"
    )


def test_parse_arguments_requires_full_commits() -> None:
    """A short commit could name a different object later, so the command line refuses it."""
    with pytest.raises(SystemExit):
        ab.parse_arguments(["--reference=abc1234", f"--candidate={CANDIDATE}"])
    arguments = ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}"])
    assert arguments.process_rounds == 3 and arguments.presets == ("rfdetr", "wide")
    assert arguments.gain_presets == ("rfdetr",)


def test_parse_arguments_selects_one_gated_preset() -> None:
    """A run may compare a subset of the gated presets."""
    arguments = ab.parse_arguments(
        [f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", "--presets=wide", "--gain-presets=wide"]
    )
    assert arguments.presets == arguments.gain_presets == ("wide",)


@pytest.mark.parametrize(
    ("median", "worst", "expected"),
    [
        pytest.param(1.0, 1.0, "PASS", id="no-speedup"),
        pytest.param(1.03, 1.03, "FAIL", id="median-exceeds-guard"),
        pytest.param(1.0, 1.11, "FAIL", id="slowest-shape-exceeds-guard"),
    ],
)
def test_guard_only_wide_selection_uses_both_guards(median: float, worst: float, expected: str) -> None:
    """A wide-only run can pass without a speedup while either guard can still fail."""
    arguments = ab.parse_arguments(
        [f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", "--presets", "wide", "--gain-presets", "none"]
    )
    assert arguments.presets == ("wide",)
    assert arguments.gain_presets == ()

    comparison = _comparison("wide", median)
    comparison.candidate[max(comparison.candidate)] = worst
    report = ab.format_comparison(
        comparison, arguments.gain_threshold, arguments.guard, arguments.gain_presets, arguments.median_guard
    )
    assert report.splitlines()[-1] == (
        f"{expected}: wide median ratio {median:.4f}, worst ratio {worst:.4f} (needs at most 1.0200 and 1.1000)"
    )


@pytest.mark.parametrize(
    "presets",
    [
        pytest.param("readme", id="no-fixed-workload"),
        pytest.param("rfdetr,readme", id="one-of-two-unsupported"),
        pytest.param("", id="empty"),
        pytest.param(",", id="only-separators"),
        pytest.param("wide,wide", id="repeated"),
    ],
)
def test_parse_arguments_rejects_presets_that_cannot_reach_a_verdict(
    presets: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A preset without a fixed workload would always end INCOMPLETE, so the command line refuses it up front."""
    with pytest.raises(SystemExit) as raised:
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", f"--presets={presets}"])
    assert raised.value.code == 2
    assert "--presets" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        pytest.param(("--gain-presets=",), "must name at least one preset", id="empty"),
        pytest.param(("--gain-presets=,",), "must name at least one preset", id="only-separators"),
        pytest.param(("--gain-presets=wide,wide",), "names a preset more than once", id="duplicate"),
        pytest.param(("--gain-presets=wide,readme",), "unsupported: readme", id="unknown"),
        pytest.param(("--gain-presets=none,rfdetr",), "--gain-presets=none must be used alone", id="mixed-none"),
        pytest.param(("--presets=rfdetr", "--gain-presets=wide"), "must be a subset of --presets", id="not-run"),
        pytest.param(("--presets=wide",), "must be a subset of --presets", id="default-not-run"),
    ],
)
def test_parse_arguments_rejects_invalid_gain_presets(
    selection: tuple[str, ...], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject invalid selections of presets that must show a gain."""
    with pytest.raises(SystemExit) as raised:
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", *selection])
    assert raised.value.code == 2
    error = capsys.readouterr().err
    assert "error: --gain-presets" in error
    assert message in error


@pytest.mark.parametrize("option", ["--gain-threshold", "--median-guard", "--guard"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-1", "fast"])
def test_parse_arguments_rejects_a_ratio_limit_that_is_not_positive_and_finite(
    option: str, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NaN, infinite or non-positive limit would decide every verdict the same way, so it is a usage error."""
    with pytest.raises(SystemExit) as raised:
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", f"{option}={value}"])
    assert raised.value.code == 2
    assert f"argument {option}: expected a positive finite number" in capsys.readouterr().err


@patch.dict(
    os.environ,
    {
        "TLA_BENCHMARK_SOURCE_PATH": "/elsewhere",
        "TLA_BENCHMARK_GIT_REVISION": "stale",
        "TLA_BENCHMARK_CHECKOUT": "/foreign",
    },
)
@patch.object(ab.subprocess, "run", autospec=True)
def test_run_preset_checks_out_the_revision_and_runs_from_its_own_source(runner, tmp_path: Path) -> None:
    """The benchmark must import the checkout's package, and no environment may point it elsewhere."""
    ab.run_preset(tmp_path, ab.Run("candidate", CANDIDATE), "rfdetr", 3, tmp_path / "out.jsonl")
    checkout, measure = runner.call_args_list
    assert checkout.args[0][-3:] == ["-q", "--detach", CANDIDATE]
    (command,), kwargs = measure
    assert command == [
        sys.executable,
        "benchmarks/benchmark.py",
        "--preset=rfdetr",
        "--backends=public_cuda",
        "--validation-modes=full",
        "--dtypes=float32",
        "--process-rounds=3",
        "--expect-implementation=triton",
        "--label=revision-ab",
        f"--output={tmp_path / 'out.jsonl'}",
    ]
    assert kwargs["cwd"] == tmp_path
    assert kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "src")
    assert "TLA_BENCHMARK_SOURCE_PATH" not in kwargs["env"] and "TLA_BENCHMARK_GIT_REVISION" not in kwargs["env"]
    assert "TLA_BENCHMARK_CHECKOUT" not in kwargs["env"]


@patch.object(ab, "_checkout_benchmark", lambda repo, run, lane: os.environ.copy())
def test_run_preset_raises_exit_code_of_failed_benchmark(tmp_path: Path) -> None:
    """A failed child stops the pass with its own exit code."""
    script = tmp_path / "benchmarks" / "benchmark.py"
    script.parent.mkdir()
    script.write_text("raise SystemExit(7)\n", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError) as raised:
        ab.run_preset(tmp_path, ab.Run("reference", REFERENCE), "wide", 3, tmp_path / "out.jsonl")
    assert raised.value.returncode == 7


@pytest.mark.parametrize(
    ("change", "field"),
    [
        pytest.param({"input_sha256": "e" * 64}, "input_sha256", id="different-input"),
        pytest.param(
            {"timing": {"warm_ms": {"warmup": 4, "n": 10, "timer": "wall_clock_plus_cuda_sync"}}},
            "warmup",
            id="different-warmup",
        ),
        pytest.param(
            {"measurement_scope": {"kind": "cpu_solver_latency", "included": [], "excluded": []}},
            "measurement_scope",
            id="different-scope",
        ),
    ],
)
def test_comparison_rejects_mismatched_measurement_protocol(tmp_path: Path, change: dict, field: str) -> None:
    """Different inputs or timing settings cannot qualify for a comparison."""
    shape = (52, 300, 1)
    reference = ab.measurement_protocols([_record(tmp_path, REFERENCE, shape, 0)])
    candidate = ab.measurement_protocols([_record(tmp_path, CANDIDATE, shape, 0, **change)])
    ab.check_matching_protocols(reference, reference, "rfdetr", "repeat")
    with pytest.raises(ValueError, match=field):
        ab.check_matching_protocols(reference, candidate, "rfdetr", "candidate")


def test_opposing_shape_drift_cannot_cancel() -> None:
    """A direction change between shapes cannot erase evidence of drift."""
    shapes = sorted(ab.PRESET_SHAPES["rfdetr"])
    half = len(shapes) // 2
    reference = dict.fromkeys(shapes, 1.0)
    candidate = {shape: 0.70 if index < half else 1.0 for index, shape in enumerate(shapes)}
    repeat = {shape: 0.70 if index < half else 1.30 for index, shape in enumerate(shapes)}
    assert ab.verdict(ab.compare("rfdetr", reference, candidate, repeat), 0.90, 1.03).startswith("FAIL")


def test_validated_records_takes_each_median_from_the_rounds_in_any_row_order(tmp_path: Path) -> None:
    """A shape's median is the median of its rounds, whichever row comes last in the file."""
    repo = tmp_path.resolve()
    records = _rounds_of(repo, (52, 300, 1), [3.0, 1.0, 2.0]) + _rounds_of(repo, (52, 300, 2), [4.0, 5.0, 4.0])
    validated = ab.validated_records(_write(tmp_path / "ok.jsonl", records), REFERENCE, repo, ROUNDS)
    assert ab.warm_medians(validated) == {(52, 300, 1): 2.0, (52, 300, 2): 4.0}
    assert ab.warm_medians(list(reversed(validated))) == ab.warm_medians(validated)


def test_validated_records_tolerates_float_rounding_in_the_aggregate(tmp_path: Path) -> None:
    """The aggregate is compared with a tight relative tolerance, not bit for bit."""
    repo = tmp_path.resolve()
    records = _rounds_of(repo, (52, 300, 1), [3.0, 1.0, 2.0])
    for row in records:
        row["process_statistics"]["warm_median_ms"]["median"] = 2.0 * (1 + 1e-12)
    assert len(ab.validated_records(_write(tmp_path / "ok.jsonl", records), REFERENCE, repo, ROUNDS)) == ROUNDS


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda rows: rows[-1]["process_statistics"]["warm_median_ms"].update(median=0.5), id="last-row"),
        pytest.param(lambda rows: rows[0]["process_statistics"]["warm_median_ms"].update(median=0.5), id="first-row"),
        pytest.param(
            lambda rows: rows[0]["process_statistics"]["warm_median_ms"].update(samples=[1.0, 2.0, 9.0]),
            id="samples",
        ),
        pytest.param(lambda rows: rows[0]["process_statistics"]["warm_median_ms"].pop("samples"), id="no-samples"),
        pytest.param(lambda rows: rows[1]["timing"]["warm_ms"].update(median=9.0), id="round-median"),
        pytest.param(lambda rows: rows[1]["timing"]["warm_ms"].update(median=float("inf")), id="infinite-round"),
    ],
)
def test_validated_records_rejects_an_aggregate_that_contradicts_its_rounds(tmp_path: Path, corrupt) -> None:
    """Each row's aggregate must be the median of its shape's rounds, so no single row can decide the verdict."""
    repo = tmp_path.resolve()
    records = _rounds_of(repo, (52, 300, 1), [3.0, 1.0, 2.0])
    corrupt(records)
    with pytest.raises(ValueError, match="per-round warm medians|round median"):
        ab.validated_records(_write(tmp_path / "bad.jsonl", records), REFERENCE, repo, ROUNDS)


def _fake_session(monkeypatch: pytest.MonkeyPatch, candidate: dict[str, dict[tuple[int, int, int], float]]) -> None:
    """Replace the clone and every benchmark pass with in-process records.

    The reference and its repeat measure each preset's whole workload at 1 ms; the candidate measures the
    shapes and medians in ``candidate`` for each preset.
    """
    monkeypatch.setattr(ab.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, ""))

    def run_preset(repo: Path, run: object, preset: str, rounds: int, output: Path, *, lane) -> None:
        shapes = candidate[preset] if run.revision == CANDIDATE else dict.fromkeys(ab.PRESET_SHAPES[preset], 1.0)
        rows = [
            row
            for shape, ms in shapes.items()
            for row in _rounds_of(repo.resolve(), shape, [ms] * rounds, run.revision)
        ]
        _write(output, rows)

    monkeypatch.setattr(ab, "run_preset", run_preset)


def _main(tmp_path: Path, presets: str, *extra_args: str) -> int:
    """Run the whole comparison on the faked session and return its exit code."""
    return ab.main(
        [
            f"--reference={REFERENCE}",
            f"--candidate={CANDIDATE}",
            f"--presets={presets}",
            f"--output-dir={tmp_path}",
            *extra_args,
        ]
    )


@patch.dict(os.environ, {"TLA_BENCHMARK_CHECKOUT": "/foreign"})
def test_main_measures_indices_with_shared_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Time each revision with the shared harness, and label the resulting table."""
    harness = Path(ab.__file__).with_name("benchmark.py").resolve()
    options = [
        sys.executable,
        str(harness),
        "--preset=wide",
        "--backends=public_indices",
        "--validation-modes=off",
        "--dtypes=float32",
        "--process-rounds=3",
        "--expect-implementation=triton",
        "--label=revision-ab",
    ]
    revision = ""
    measured = []

    def run(command, *, cwd=None, env=None, **kwargs):
        nonlocal revision
        if command[:2] == ["git", "-C"]:
            revision = command[-1]
        elif command[0] != "git":
            assert command[:-1] == options
            assert env["TLA_BENCHMARK_CHECKOUT"] == str(cwd)
            assert env["PYTHONPATH"].split(os.pathsep)[0] == str(cwd / "src")
            output = Path(command[-1].removeprefix("--output="))
            median = 0.88 if revision == CANDIDATE else 1.0
            records = [
                _record(
                    cwd.resolve(),
                    revision,
                    shape,
                    round_,
                    median,
                    benchmark_path=harness,
                    backend="public_indices",
                    validation_mode="off",
                )
                for shape in sorted(ab.PRESET_SHAPES["wide"])
                for round_ in range(ROUNDS)
            ]
            _write(output, records)
            measured.append(revision)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(ab.subprocess, "run", run)
    assert _main(tmp_path, "wide", "--gain-presets=wide", "--call=indices", "--validate=off") == 0
    assert measured == [REFERENCE, CANDIDATE, REFERENCE]
    stdout = capsys.readouterr().out
    assert stdout == (tmp_path / "benchmark-ab.txt").read_text()
    assert stdout.splitlines()[0] == "Preset wide, public_indices/off: median warm time, ratio to the reference"
    assert "PASS: wide median ratio 0.8800" in stdout


@pytest.mark.parametrize(
    ("backend", "validation", "shared_script", "failure"),
    [
        pytest.param("public_cuda", "off", True, "lane", id="wrong-backend"),
        pytest.param("public_indices", "full", True, "lane", id="wrong-validation"),
        pytest.param("public_indices", "off", False, "benchmark path", id="clone-script"),
    ],
)
def test_validated_records_rejects_mismatched_indices_provenance(
    tmp_path: Path, backend: str, validation: str, shared_script: bool, failure: str
) -> None:
    """Reject evidence from a different call, validation mode, or benchmark script."""
    repo = tmp_path.resolve()
    harness = Path(ab.__file__).with_name("benchmark.py").resolve()
    script = harness if shared_script else repo / "benchmarks/benchmark.py"
    records = [
        _record(
            repo, REFERENCE, (52, 300, 1), round_, benchmark_path=script, backend=backend, validation_mode=validation
        )
        for round_ in range(ROUNDS)
    ]
    path = _write(repo / "out.jsonl", records)
    with pytest.raises(ValueError, match=failure):
        ab.validated_records(path, REFERENCE, repo, ROUNDS, lane=ab.BenchmarkLane("public_indices", "off", harness))


_RFDETR_SHAPES = sorted(ab.PRESET_SHAPES["rfdetr"])


@pytest.mark.parametrize(
    ("reference_rfdetr", "rfdetr_verdict", "exit_code"),
    [
        pytest.param(_RFDETR_SHAPES, "PASS: rfdetr median ratio 0.8800", 0, id="same-workload"),
        pytest.param(
            _RFDETR_SHAPES[:-1], "INCOMPLETE: rfdetr", ab.INCOMPLETE_EXIT_CODE, id="smaller-reference-workload"
        ),
        pytest.param(
            [*_RFDETR_SHAPES, (1, 300, 1)],
            "INCOMPLETE: rfdetr",
            ab.INCOMPLETE_EXIT_CODE,
            id="larger-reference-workload",
        ),
    ],
)
@patch.object(ab.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, ""))
def test_main_needs_same_workload_from_reference_and_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reference_rfdetr: list[tuple[int, int, int]],
    rfdetr_verdict: str,
    exit_code: int,
) -> None:
    """A reference workload other than the candidate's leaves that preset without a verdict."""

    def run_preset(repo, run, preset, rounds, output, *, lane):
        shapes = sorted(ab.PRESET_SHAPES[preset])
        if preset == "rfdetr" and run.revision == REFERENCE:
            shapes = reference_rfdetr
        ms = 0.88 if run.revision == CANDIDATE else 1.0
        _write(
            output, [row for shape in shapes for row in _rounds_of(repo.resolve(), shape, [ms] * rounds, run.revision)]
        )

    monkeypatch.setattr(ab, "run_preset", run_preset)
    assert _main(tmp_path, "rfdetr,wide") == exit_code
    stdout = capsys.readouterr().out
    assert stdout == (tmp_path / "benchmark-ab.txt").read_text()
    assert rfdetr_verdict in stdout
    assert "PASS: wide median ratio 0.8800, worst ratio 0.8800" in stdout


@pytest.mark.parametrize(
    ("failure", "last_run", "last_status"),
    [
        pytest.param(subprocess.CalledProcessError(1, ["benchmark"]), "candidate", "ab_pass_failed", id="failed-pass"),
        pytest.param(None, "reference repeat", "measured", id="measured"),
    ],
)
def test_main_archives_each_pass_and_stops_at_failed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception | None, last_run: str, last_status: str
) -> None:
    """Archive every pass's records; a failed pass is archived with its error and stops the run before a verdict."""
    _fake_session(monkeypatch, {"wide": dict.fromkeys(ab.PRESET_SHAPES["wide"], 0.88)})
    write_records = ab.run_preset

    def run_preset(repo, run, preset, rounds, output, *, lane):
        write_records(repo, run, preset, rounds, output, lane=lane)
        if failure is not None and run.label == "candidate":
            raise failure

    monkeypatch.setattr(ab, "run_preset", run_preset)
    with pytest.raises(subprocess.CalledProcessError) if failure else nullcontext():
        assert _main(tmp_path, "wide", "--gain-presets=wide") == 0

    archived = [json.loads(line) for line in (tmp_path / "benchmark-ab.jsonl").read_text().splitlines()]
    assert archived[-1]["ab_run"] == last_run
    assert archived[-1]["ab_preset"] == "wide"
    assert archived[-1]["status"] == last_status
    assert archived[-1].get("details", []) == ([str(failure)] if failure else [])
    assert sum(row["ab_run"] == "candidate" and row["status"] == "measured" for row in archived) == 12


@pytest.mark.parametrize(
    ("ratio", "verdict"), [pytest.param(0.5, "PASS", id="pass"), pytest.param(2.0, "FAIL", id="fail")]
)
def test_main_keeps_a_measured_verdict_successful(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ratio: float, verdict: str
) -> None:
    """A FAIL is a measured result like a PASS, so neither fails the run."""
    _fake_session(
        monkeypatch,
        {
            "rfdetr": dict.fromkeys(ab.PRESET_SHAPES["rfdetr"], 0.88),
            "wide": dict.fromkeys(ab.PRESET_SHAPES["wide"], ratio),
        },
    )
    assert _main(tmp_path, "rfdetr,wide") == 0
    assert (
        f"{verdict}: wide median ratio {ratio:.4f}, worst ratio {ratio:.4f}"
        in (tmp_path / "benchmark-ab.txt").read_text()
    )


@pytest.mark.parametrize(
    ("gain_presets", "wide_median", "rfdetr_worst", "wide_verdict", "rfdetr_verdict"),
    [
        pytest.param(
            "wide", 0.90, 1.10, "PASS", "PASS: rfdetr median ratio 0.8900, worst ratio 1.1000", id="wide-at-threshold"
        ),
        pytest.param(
            "wide",
            0.91,
            1.10,
            "FAIL",
            "PASS: rfdetr median ratio 0.8900, worst ratio 1.1000",
            id="wide-misses-threshold",
        ),
        pytest.param(
            "wide",
            0.90,
            1.11,
            "PASS",
            "FAIL: rfdetr median ratio 0.8900, worst ratio 1.1100",
            id="one-slow-rfdetr-shape",
        ),
        pytest.param("rfdetr,wide", 0.90, 1.11, "PASS", "PASS: rfdetr median ratio 0.8900 (gain", id="both-gain"),
        pytest.param(
            "none", 0.96, 1.11, "PASS", "FAIL: rfdetr median ratio 0.8900, worst ratio 1.1100", id="both-guard-only"
        ),
    ],
)
def test_main_applies_the_selected_gate_to_each_preset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gain_presets: str,
    wide_median: float,
    rfdetr_worst: float,
    wide_verdict: str,
    rfdetr_verdict: str,
) -> None:
    """A slow shape fails the guard while a gain verdict depends on the median."""
    rfdetr = dict.fromkeys(ab.PRESET_SHAPES["rfdetr"], 0.89)
    rfdetr[max(rfdetr)] = rfdetr_worst
    wide = dict(zip(sorted(ab.PRESET_SHAPES["wide"]), (0.85, wide_median, wide_median, 1.05), strict=True))
    _fake_session(monkeypatch, {"rfdetr": rfdetr, "wide": wide})
    assert _main(tmp_path, "rfdetr,wide", f"--gain-presets={gain_presets}") == 0
    summary = (tmp_path / "benchmark-ab.txt").read_text()
    assert rfdetr_verdict in summary
    assert f"{wide_verdict}: wide median ratio {wide_median:.4f}" in summary


def test_wide_gain_must_exceed_the_median_absolute_reference_drift() -> None:
    """Equal drift fails even when the candidate meets the ratio threshold."""
    shapes = sorted(ab.PRESET_SHAPES["wide"])
    repeat = dict(zip(shapes, (0.75, 0.875, 1.125, 1.125), strict=True))
    comparison = ab.Comparison("wide", dict.fromkeys(shapes, 0.875), repeat, [])
    assert ab.verdict(comparison, 0.90, 1.03, gain_presets=("wide",)) == (
        "FAIL: wide median ratio 0.8750 (gain 12.50%, needs at most 0.9000 and more than the drift 12.50%)"
    )


@pytest.mark.parametrize(
    "extra_args", [pytest.param((), id="wide-guard"), pytest.param(("--gain-presets=wide",), id="wide-gain")]
)
def test_main_fails_an_incomplete_comparison_after_writing_every_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], extra_args: tuple[str, ...]
) -> None:
    """Missing coverage on one preset fails the run, and the other preset's verdict is still written."""
    partial_wide = dict.fromkeys(sorted(ab.PRESET_SHAPES["wide"])[:-1], 0.5)
    _fake_session(monkeypatch, {"rfdetr": dict.fromkeys(ab.PRESET_SHAPES["rfdetr"], 0.5), "wide": partial_wide})
    code = _main(tmp_path, "rfdetr,wide", *extra_args)
    assert code != 0
    assert code == ab.INCOMPLETE_EXIT_CODE
    summary = (tmp_path / "benchmark-ab.txt").read_text()
    assert "PASS: rfdetr" in summary and "INCOMPLETE: wide" in summary
    assert "INCOMPLETE: no verdict for wide (candidate)" in capsys.readouterr().err


@pytest.mark.parametrize(
    "presets", [pytest.param("rfdetr,wide", id="disjoint-last"), pytest.param("wide,rfdetr", id="disjoint-first")]
)
def test_main_ends_a_comparison_without_shared_shapes_as_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], presets: str
) -> None:
    """A candidate measuring none of the reference's shapes writes every table and exits with the INCOMPLETE code."""
    _fake_session(monkeypatch, {"rfdetr": dict.fromkeys(ab.PRESET_SHAPES["rfdetr"], 0.5), "wide": {(7, 300, 7): 0.5}})
    assert _main(tmp_path, presets) == ab.INCOMPLETE_EXIT_CODE
    summary = (tmp_path / "benchmark-ab.txt").read_text()
    assert "PASS: rfdetr" in summary
    assert "INCOMPLETE: wide lacks full matched shape coverage" in summary
    assert "Shapes measured by only one revision: 7 x 300 x 7, 208 x 300 x 300" in summary
    assert "INCOMPLETE: no verdict for wide (candidate)" in capsys.readouterr().err
