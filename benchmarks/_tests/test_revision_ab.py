"""Tests for the same-session revision comparison; none needs a GPU."""

import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
from contextlib import nullcontext
from decimal import Decimal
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


def test_build_passes_keeps_each_preset_and_its_runs_in_order() -> None:
    """Keep the reference, candidate, and repeat adjacent for each preset."""
    reference, candidate, repeat = runs = ab.build_runs(REFERENCE, CANDIDATE)
    assert ab._build_passes(["wide", "rfdetr"], runs) == [
        ("wide", 0, reference),
        ("wide", 1, candidate),
        ("wide", 2, repeat),
        ("rfdetr", 0, reference),
        ("rfdetr", 1, candidate),
        ("rfdetr", 2, repeat),
    ]


@pytest.mark.parametrize(
    ("line", "total_cases", "expected", "completed"),
    [
        pytest.param(
            "Benchmark cases: 2/12\n", 66, "A/B pass 4/6 (wide, reference) · Benchmark cases: 56/66\n", 2, id="known"
        ),
        pytest.param(" warning with spaces \r\n", 66, " warning with spaces \r\n", None, id="diagnostic"),
        pytest.param("Benchmark cases: 2/12 retrying\n", 66, "Benchmark cases: 2/12 retrying\n", None, id="extra-text"),
        pytest.param(
            "Benchmark cases:  17%|█▋        | 2/12 [00:01<00:05,  1.90case/s]\r",
            66,
            "A/B pass 4/6 (wide, reference) · Benchmark cases: 56/66\r",
            2,
            id="tqdm-redraw",
        ),
        pytest.param(
            "Benchmark cases:   0%|          | 0/12 [00:00<?, ?case/s]\r",
            66,
            "A/B pass 4/6 (wide, reference) · Benchmark cases: 54/66\r",
            0,
            id="tqdm-start",
        ),
        pytest.param(
            "Benchmark cases: 100%|##########| 12/12 [00:06<00:00,  1.90case/s]  \n",
            66,
            "A/B pass 4/6 (wide, reference) · Benchmark cases: 66/66\n",
            12,
            id="tqdm-ascii-final-padded",
        ),
        pytest.param(
            "Benchmark cases:  17%|��        | 2/12 [00:01<00:05,  1.90case/s]\r",
            66,
            "A/B pass 4/6 (wide, reference) · Benchmark cases: 56/66\r",
            2,
            id="tqdm-undecodable-bar",
        ),
        pytest.param(
            "Benchmark cases:  17%|█▋        | 2/12 [00:01<00:05,  1.90case/s] retrying\n",
            66,
            "Benchmark cases:  17%|█▋        | 2/12 [00:01<00:05,  1.90case/s] retrying\n",
            None,
            id="tqdm-extra-text",
        ),
        pytest.param("\r", 66, "\r", None, id="bare-carriage-return"),
    ],
)
def test_rewrite_progress_only_changes_exact_case_lines(
    line: str, total_cases: int, expected: str, completed: int | None
) -> None:
    """Number exact case lines against the global total and keep other child messages intact."""
    assert ab._rewrite_progress(line, 4, 6, "wide", "reference", 54, total_cases) == (expected, completed)


def test_parse_arguments_splits_and_checks_extra_candidates() -> None:
    """Extra candidates must be full commits, like the main two."""
    arguments = ab.parse_arguments(
        [f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", f"--extra-candidates={'c' * 40},{'d' * 40}"]
    )
    assert arguments.extra_candidates == ("c" * 40, "d" * 40)
    with pytest.raises(SystemExit):
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", "--extra-candidates=abc"])


def test_format_comparison_names_an_extra_candidate() -> None:
    """The table of an extra candidate says which revision it is; the main candidate keeps the plain header."""
    shapes = {(1, 300, 1): 1.0}
    named = ab.compare("rfdetr", shapes, shapes, shapes, "candidate ccccccc")
    assert "(candidate ccccccc)" in ab.format_comparison(named, 0.90, 1.03)
    assert "(" not in ab.format_comparison(ab.compare("rfdetr", shapes, shapes, shapes), 0.90, 1.03).splitlines()[0]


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
        f"{expected}: wide median ratio {median:.3f}, worst ratio {worst:.3f} (needs at most 1.02 and 1.10)"
    )


def test_parse_arguments_default_guard_limits() -> None:
    """The default limits allow a 2% median slowdown and a 10% peak, and each can be tuned."""
    commits = [f"--reference={REFERENCE}", f"--candidate={CANDIDATE}"]
    arguments = ab.parse_arguments(commits)
    assert (arguments.median_guard, arguments.guard) == (1.02, 1.10)
    assert ab.parse_arguments([*commits, "--median-guard=1.01"]).median_guard == 1.01


@pytest.mark.parametrize(
    ("options", "call", "validation"),
    [
        pytest.param([], "assignment", "full", id="default"),
        pytest.param(["--call=indices"], "indices", "full", id="indices-full"),
        pytest.param(["--call", "indices", "--validate", "off"], "indices", "off", id="indices-off"),
    ],
)
def test_parse_arguments_selects_call_and_validation(options: list[str], call: str, validation: str) -> None:
    """Select one public call and default to full validation for either call."""
    arguments = ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", *options])
    assert (arguments.call, arguments.validate) == (call, validation)


def test_parse_arguments_requires_indices_for_validation_off(capsys: pytest.CaptureFixture[str]) -> None:
    """Disabling validation is a usage error for the default assignment call."""
    with pytest.raises(SystemExit) as raised:
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", "--validate=off"])
    assert raised.value.code == 2
    assert "--validate off requires --call indices" in capsys.readouterr().err


def test_format_comparison_lists_shapes_summary_and_verdict() -> None:
    """The text a reader sees names every shape, the median, the worst ratio and the verdict."""
    text = ab.format_comparison(_comparison("rfdetr", 0.88), 0.90, 1.03)
    assert "52 x 300 x 2" in text and "624 x 300 x 30" in text
    assert "median" in text and "worst" in text
    assert text.splitlines()[-1] == (
        "PASS: rfdetr median ratio 0.880 (gain 12.0%, needs at most 0.90 and more than the drift 0.0%)"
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
        f"{expected}: wide median ratio {median:.3f}, worst ratio {worst:.3f} (needs at most 1.02 and 1.10)"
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
        pytest.param(("--presets=rfdetr", "--gain-presets=wide"), "not in --presets: wide", id="not-run"),
        pytest.param(("--presets=wide",), "not in --presets: rfdetr", id="default-not-run"),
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


@pytest.mark.parametrize(
    ("selection", "suggestions"),
    [
        pytest.param(
            ("--presets=wide",), ("--gain-presets=wide", "--gain-presets=none"), id="default-gain-preset-not-run"
        ),
        pytest.param(("--presets=rfdetr", "--gain-presets=wide"), ("--gain-presets=rfdetr",), id="no-gain-preset-run"),
        pytest.param(("--presets=rfdetr", "--gain-presets=rfdetr,wide"), ("--gain-presets=rfdetr",), id="one-not-run"),
    ],
)
def test_parse_arguments_names_the_gain_presets_to_pass(
    selection: tuple[str, ...], suggestions: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    """A gain selection outside the run is a usage error that names a selection the run accepts."""
    with pytest.raises(SystemExit) as raised:
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", *selection])
    assert raised.value.code == 2
    error = capsys.readouterr().err
    assert all(f"pass {suggestion}" in error for suggestion in suggestions)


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


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_parse_arguments_rejects_process_rounds_below_one(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    """A run without a whole positive number of rounds measures nothing, so it fails before cloning."""
    with pytest.raises(SystemExit) as raised:
        ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", f"--process-rounds={value}"])
    assert raised.value.code == 2
    assert "argument --process-rounds: expected a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("option", "value", "preset", "ratio", "limits"),
    [
        pytest.param("--median-guard", 1.025, "wide", 1.022, "(needs at most 1.025 and 1.10)", id="median-guard"),
        pytest.param("--guard", 1.105, "wide", 1.0, "(needs at most 1.02 and 1.105)", id="guard"),
        pytest.param("--gain-threshold", 0.905, "rfdetr", 0.9, "needs at most 0.905 and more than", id="gain"),
    ],
)
def test_verdict_prints_a_custom_limit_at_the_precision_it_was_given(
    option: str, value: float, preset: str, ratio: float, limits: str
) -> None:
    """A limit with more than two decimals prints in full, so a PASS never shows a lower limit than its ratio."""
    arguments = ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}", f"{option}={value}"])
    text = ab.verdict(
        _comparison(preset, ratio),
        arguments.gain_threshold,
        arguments.guard,
        gain_presets=arguments.gain_presets,
        median_guard=arguments.median_guard,
    )
    assert text.startswith("PASS")
    assert limits in text


@pytest.mark.parametrize(
    ("present", "expected"),
    [
        pytest.param(["benchmarks/benchmark.py"], "benchmarks/benchmark.py", id="current-layout"),
        pytest.param(["tests/benchmark.py"], "tests/benchmark.py", id="historical-layout"),
        pytest.param(["benchmarks/benchmark.py", "tests/benchmark.py"], "benchmarks/benchmark.py", id="newest-wins"),
        pytest.param([], "benchmarks/benchmark.py", id="neither-defaults-to-current"),
    ],
)
def test_benchmark_script_finds_the_layout_of_each_revision(tmp_path: Path, present: list[str], expected: str) -> None:
    """The comparison locates the benchmark under either supported directory."""
    for script in present:
        (tmp_path / script).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / script).write_text("")
    assert ab.benchmark_script(tmp_path) == expected


def test_run_preset_runs_a_revision_that_keeps_its_script_under_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reference from before the move to the benchmarks directory is run from its own location."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/benchmark.py").write_text("")
    monkeypatch.setattr(ab, "_checkout_benchmark", lambda repo, run, lane: {})
    with patch.object(ab.subprocess, "Popen", autospec=True) as popen:
        popen.return_value.__enter__.return_value.wait.return_value = 0
        ab.run_preset(
            tmp_path, ab.Run("reference", REFERENCE), "rfdetr", 3, tmp_path / "out.jsonl", lambda line: (line, None)
        )
    assert popen.call_args.args[0][1] == "tests/benchmark.py"


def test_run_preset_checks_out_the_revision_and_runs_from_its_own_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The benchmark must import the checkout's package, and no environment may point it elsewhere."""
    calls = []
    monkeypatch.setenv("TLA_BENCHMARK_SOURCE_PATH", "/elsewhere")
    monkeypatch.setenv("TLA_BENCHMARK_GIT_REVISION", "stale")
    monkeypatch.setenv("TLA_BENCHMARK_CHECKOUT", "/foreign")
    monkeypatch.setattr(ab.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    with patch.object(ab.subprocess, "Popen", autospec=True) as popen:
        popen.return_value.__enter__.return_value.wait.return_value = 0
        ab.run_preset(
            tmp_path, ab.Run("candidate", CANDIDATE), "rfdetr", 3, tmp_path / "out.jsonl", lambda line: (line, None)
        )
    (checkout,) = calls
    assert checkout[0][-3:] == ["-q", "--detach", CANDIDATE]
    (command,), kwargs = popen.call_args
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


@pytest.mark.parametrize(
    ("returncode", "stdout", "expected"),
    [
        pytest.param(0, b"54\n", 54, id="count"),
        pytest.param(2, b"54\n", None, id="old-cli"),
        pytest.param(0, b"54\n12\n", None, id="multiple-integers"),
        pytest.param(0, b"count: 54\n", None, id="diagnostics"),
        pytest.param(0, b"0\n", None, id="zero"),
    ],
)
def test_case_count_uses_candidate_cli_and_accepts_only_positive_integer(
    tmp_path: Path, returncode: int, stdout: bytes, expected: int | None
) -> None:
    """Probe with the same workload selectors and import environment as a measured pass."""
    candidate = ab.Run("candidate", CANDIDATE)
    environment = {"PYTHONPATH": str(tmp_path / "src")}
    with (
        patch.object(ab, "_checkout_benchmark", autospec=True, return_value=environment) as checkout,
        patch.object(ab.subprocess, "run", autospec=True) as runner,
    ):
        runner.return_value = subprocess.CompletedProcess([], returncode, stdout=stdout)
        assert ab._count_cases(tmp_path, candidate, "rfdetr", 3, has_count_option=True) == expected
    checkout.assert_called_once_with(tmp_path, candidate, ab._ASSIGNMENT_LANE)
    assert runner.call_args.args[0] == [
        sys.executable,
        "benchmarks/benchmark.py",
        "--count-cases",
        "--preset=rfdetr",
        "--backends=public_cuda",
        "--validation-modes=full",
        "--dtypes=float32",
        "--process-rounds=3",
    ]
    assert runner.call_args.kwargs["cwd"] == tmp_path
    assert runner.call_args.kwargs["env"] is environment


def test_case_count_runs_a_historical_matrix_without_measuring(tmp_path: Path) -> None:
    """A historical script uses its normal sibling imports without entering the main block."""
    script = tmp_path / "tests" / "benchmark.py"
    script.parent.mkdir()
    (script.parent / "preset_cases.py").write_text("SHAPES_PER_ROUND = 4\n", encoding="utf-8")
    script.write_text(
        "import sys\n"
        "from preset_cases import SHAPES_PER_ROUND\n"
        "def _arguments():\n"
        "    assert sys.argv[1:] == ['--preset=wide', '--backends=public_cuda', '--validation-modes=full',"
        " '--dtypes=float32', '--process-rounds=3']\n"
        "    return int(sys.argv[-1].split('=')[1])\n"
        "def _case_matrix(rounds):\n"
        "    return list(range(SHAPES_PER_ROUND * rounds))\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit('measurement started')\n",
        encoding="utf-8",
    )
    reference = ab.Run("reference", REFERENCE)
    with patch.object(ab, "_checkout_benchmark", autospec=True, return_value=os.environ.copy()) as checkout:
        assert ab._count_cases(tmp_path, reference, "wide", 3, has_count_option=False) == 12
    checkout.assert_called_once_with(tmp_path, reference, ab._ASSIGNMENT_LANE)


def test_run_preset_forwards_both_streams_and_drains_stderr_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A historical child needs only its existing flags and its final diagnostics survive a failure."""
    script = tmp_path / "tests" / "benchmark.py"
    script.parent.mkdir()
    script.write_text(
        "import sys\n"
        "assert '--count-cases' not in sys.argv\n"
        "print('child stdout')\n"
        "sys.stderr.buffer.write(b' warning \\r\\nBenchmark cases: 1/3\\nlast diagnostic')\n"
        "raise SystemExit(7)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ab, "_checkout_benchmark", lambda repo, run, lane: os.environ.copy())
    run = ab.Run("reference", REFERENCE)

    def rewrite_stderr(line: str) -> tuple[str, int | None]:
        return ab._rewrite_progress(line, 4, 6, "wide", run.label, 9, 18)

    with pytest.raises(subprocess.CalledProcessError) as raised:
        ab.run_preset(tmp_path, run, "wide", 3, tmp_path / "out.jsonl", rewrite_stderr)

    assert raised.value.returncode == 7
    assert capfd.readouterr() == (
        "child stdout\n",
        " warning \r\nA/B pass 4/6 (wide, reference) · Benchmark cases: 10/18\nlast diagnostic",
    )


def test_run_preset_counts_a_historical_tqdm_bar_in_the_session_total(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A revision that draws a tqdm bar on a pipe still advances the one running count, case by case."""
    script = tmp_path / "tests" / "benchmark.py"
    script.parent.mkdir()
    script.write_text(
        "from tqdm.auto import tqdm\n"
        "for _ in tqdm(range(3), desc='Benchmark cases', unit='case', mininterval=0):\n"
        "    pass\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ab, "_checkout_benchmark", lambda repo, run, lane: os.environ.copy())
    run = ab.Run("reference", REFERENCE)

    def rewrite_stderr(line: str) -> tuple[str, int | None]:
        return ab._rewrite_progress(line, 4, 6, "wide", run.label, 9, 18)

    assert ab.run_preset(tmp_path, run, "wide", 3, tmp_path / "out.jsonl", rewrite_stderr) == 3
    progress = [line for line in capfd.readouterr().err.replace("\r", "\n").splitlines() if line]
    assert progress
    assert all(line.startswith("A/B pass 4/6 (wide, reference) · Benchmark cases: ") for line in progress)
    assert progress[-1].endswith(" 12/18")


@pytest.mark.parametrize(
    ("change", "field"),
    [
        pytest.param({"input_sha256": "e" * 64}, "input_sha256", id="different-input"),
        pytest.param(
            {"timing": {"warm_ms": {"warmup": 4, "n": 10, "timer": "wall_clock_plus_cuda_sync"}}},
            "warmup",
            id="different-warmup",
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


def test_failed_pass_archives_child_records_and_previous_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Diagnostic records are available when the candidate subprocess exits nonzero."""
    _fake_session(monkeypatch, {preset: dict.fromkeys(ab.PRESET_SHAPES[preset], 0.88) for preset in ab.PRESETS})
    write_records = ab.run_preset

    def run_preset(repo, run, preset, rounds, output, rewrite_stderr, *, lane):
        if preset == "wide" and run.label == "candidate":
            _write(output, [{"status": "identity_failed", "details": ["parity check failed"]}])
            raise subprocess.CalledProcessError(1, ["benchmark.py"])
        write_records(repo, run, preset, rounds, output, rewrite_stderr, lane=lane)

    monkeypatch.setattr(ab, "run_preset", run_preset)
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _main(tmp_path, "rfdetr,wide")
    records = [json.loads(line) for line in (tmp_path / "benchmark-ab.jsonl").read_text().splitlines()]
    assert raised.value.returncode == 1
    previous_passes = list(dict.fromkeys((record["ab_preset"], record["ab_run"]) for record in records[:-2]))
    assert previous_passes == [
        ("rfdetr", "reference"),
        ("rfdetr", "candidate"),
        ("rfdetr", "reference repeat"),
        ("wide", "reference"),
    ]
    assert all(record["status"] == "measured" for record in records[:-2])
    assert records[-2]["ab_revision"] == CANDIDATE and records[-2]["status"] == "identity_failed"
    assert records[-1]["status"] == "ab_pass_failed"
    summary = (tmp_path / "benchmark-ab.txt").read_text()
    assert "PASS: rfdetr median ratio 0.880" in summary
    assert "wide" not in summary


@patch.object(ab.subprocess, "run", autospec=True)
def test_incompatible_historical_layout_fails_before_measurement(checkout, tmp_path: Path) -> None:
    """A revision without a src-layout package fails before launching its benchmark."""
    script = tmp_path / "tests" / "benchmark.py"
    script.parent.mkdir()
    script.touch()
    with pytest.raises(ValueError, match="incompatible benchmark.*src/torch_linear_assignment"):
        ab.check_benchmark_compatibility(tmp_path, ab.Run("reference", REFERENCE), ["rfdetr"])
    checkout.assert_called_once()


#: The public-call scope every compatible benchmark revision writes on CUDA, before its validation labels.
_PUBLIC_CALL_INCLUDED = (
    "backend adapter invocation",
    "solver workspace allocation",
    "solver execution",
    "result construction and conversion",
    "CUDA completion synchronization",
)
_PUBLIC_CALL_EXCLUDED = (
    "benchmark and backend imports",
    "input generation",
    "SciPy oracle construction",
    "post-timing parity diagnostics",
    "CUDA context creation",
    "host-to-device input transfer",
)
_HISTORICAL_LABELS = ("solver validation",)
_CURRENT_FULL_LABELS = ("in-kernel validation", "checked-mode validation outside the kernel")


def _scope(*validation_labels: str) -> dict:
    """A public-call measurement scope carrying the given validation labels, as the benchmark appends them."""
    return {
        "kind": "device_resident_solver_latency",
        "included": [*_PUBLIC_CALL_INCLUDED, *validation_labels],
        "excluded": list(_PUBLIC_CALL_EXCLUDED),
    }


def _protocols(repo: Path, revision: str, scope: dict, validation_mode: str = "full") -> dict:
    """The comparable protocol of one record with the given scope."""
    record = _record(repo, revision, (52, 300, 1), 0, measurement_scope=scope, validation_mode=validation_mode)
    return ab.measurement_protocols([record])


@pytest.mark.parametrize(
    ("validation_mode", "current_labels"),
    [
        pytest.param("full", _CURRENT_FULL_LABELS, id="full"),
        pytest.param("off", ("in-kernel validation",), id="off"),
    ],
)
def test_reference_from_an_older_benchmark_matches_the_current_scope_labels(
    tmp_path: Path, validation_mode: str, current_labels: tuple[str, ...]
) -> None:
    """An older benchmark's one validation label names the same full public call as the current labels."""
    historical = _protocols(tmp_path, REFERENCE, _scope(*_HISTORICAL_LABELS), validation_mode)
    current = _protocols(tmp_path, CANDIDATE, _scope(*current_labels), validation_mode)
    ab.check_matching_protocols(historical, current, "rfdetr", "candidate")
    ab.check_matching_protocols(current, historical, "rfdetr", "reference repeat")


@pytest.mark.parametrize(
    "candidate_scope",
    [
        pytest.param(_scope(), id="no-validation-label"),
        pytest.param(_scope("in-kernel validation"), id="checked-mode-label-missing"),
        pytest.param(_scope(*_CURRENT_FULL_LABELS, "host readback"), id="unknown-extra-label"),
        pytest.param(_scope(*_HISTORICAL_LABELS, *_CURRENT_FULL_LABELS), id="both-generations"),
        pytest.param({**_scope(*_CURRENT_FULL_LABELS), "excluded": []}, id="different-exclusions"),
        pytest.param({**_scope(*_CURRENT_FULL_LABELS), "kind": "cpu_solver_latency"}, id="different-kind"),
    ],
)
def test_scope_translation_still_rejects_a_different_protocol(tmp_path: Path, candidate_scope: dict) -> None:
    """Only the known historical label is translated; any other scope difference keeps the passes apart."""
    historical = _protocols(tmp_path, REFERENCE, _scope(*_HISTORICAL_LABELS))
    with pytest.raises(ValueError, match="measurement_scope"):
        ab.check_matching_protocols(historical, _protocols(tmp_path, CANDIDATE, candidate_scope), "rfdetr", "candidate")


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
    """Replace the clone, the preflight and every benchmark pass with in-process records.

    The reference and its repeat measure each preset's whole workload at 1 ms; the candidate measures the
    shapes and medians in ``candidate`` for each preset.
    """
    monkeypatch.setattr(ab.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, ""))
    monkeypatch.setattr(ab, "check_benchmark_compatibility", lambda repo, run, presets, *, lane: True)
    monkeypatch.setattr(
        ab,
        "_count_cases",
        lambda repo, run, preset, rounds, *, has_count_option, lane: len(ab.PRESET_SHAPES[preset]) * rounds,
    )

    def run_preset(repo: Path, run: object, preset: str, rounds: int, output: Path, rewrite_stderr, *, lane) -> None:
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


def test_main_counts_and_measures_indices_with_shared_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Count and time each revision with the shared harness, and label the resulting table."""
    harness = Path(ab.__file__).with_name("benchmark.py").resolve()
    options = [
        sys.executable,
        str(harness),
        "--preset=wide",
        "--backends=public_indices",
        "--validation-modes=off",
        "--dtypes=float32",
        "--process-rounds=3",
    ]
    monkeypatch.setenv("TLA_BENCHMARK_CHECKOUT", "/foreign")
    revision = ""
    counted = []
    measured = []

    def run(command, *, cwd=None, env=None, **kwargs):
        nonlocal revision
        if command[:2] == ["git", "clone"]:
            source = Path(command[-1]) / "src/torch_linear_assignment/assignment.py"
            source.parent.mkdir(parents=True)
            source.write_text("def batch_linear_assignment_indices(cost):\n    pass\n", encoding="utf-8")
        elif command[0] == "git":
            revision = command[-1]
        else:
            assert command == [*options[:2], "--count-cases", *options[2:]]
            assert env["TLA_BENCHMARK_CHECKOUT"] == str(cwd)
            assert env["PYTHONPATH"].split(os.pathsep)[0] == str(cwd / "src")
            counted.append(revision)
        return subprocess.CompletedProcess(command, 0, stdout=b"12\n")

    with patch.object(ab.subprocess, "Popen", autospec=True) as popen:
        child = popen.return_value.__enter__.return_value
        child.wait.return_value = 0

        def measure(command, *, cwd, env, **kwargs):
            assert command[:-1] == [*options, "--expect-implementation=triton", "--label=revision-ab"]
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
            child.stderr.__iter__.return_value = iter(["Benchmark cases: 12/12\n"])
            measured.append(revision)
            return popen.return_value

        monkeypatch.setattr(ab.subprocess, "run", run)
        popen.side_effect = measure
        assert _main(tmp_path, "wide", "--gain-presets=wide", "--call=indices", "--validate=off") == 0
    assert counted == [REFERENCE, CANDIDATE]
    assert measured == [REFERENCE, CANDIDATE, REFERENCE]
    stdout = capsys.readouterr().out
    assert stdout == (tmp_path / "benchmark-ab.txt").read_text()
    assert stdout.splitlines()[0] == "Preset wide, public_indices/off: median warm time, ratio to the reference"
    assert "PASS: wide median ratio 0.880" in stdout


def test_main_refuses_revision_without_indices_function_before_counting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old candidate fails preflight even if its source mentions the function name."""

    def run(command, **kwargs):
        assert command[0] == "git"
        if command[1] == "clone":
            source = Path(command[-1]) / "src/torch_linear_assignment/assignment.py"
            source.parent.mkdir(parents=True)
        else:
            source = Path(command[2]) / "src/torch_linear_assignment/assignment.py"
            definition = (
                "def batch_linear_assignment_indices(cost):\n    pass\n"
                if command[-1] == REFERENCE
                else "# def batch_linear_assignment_indices(cost):\n"
            )
            source.write_text(definition, encoding="utf-8")

    monkeypatch.setattr(ab.subprocess, "run", run)
    with (
        patch.object(ab.subprocess, "Popen", autospec=True) as popen,
        pytest.raises(ValueError, match=rf"{CANDIDATE}.*batch_linear_assignment_indices"),
    ):
        _main(tmp_path, "rfdetr", "--call=indices")
    popen.assert_not_called()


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
    ("reference_rfdetr", "expected_counts", "rfdetr_verdict", "exit_code"),
    [
        pytest.param(
            _RFDETR_SHAPES,
            ["54/198", "108/198", "162/198", "174/198", "186/198", "198/198"],
            "PASS: rfdetr median ratio 0.880",
            0,
            id="same-workload",
        ),
        pytest.param(
            _RFDETR_SHAPES[:-1],
            ["51/192", "105/192", "156/192", "168/192", "180/192", "192/192"],
            "INCOMPLETE: rfdetr",
            ab.INCOMPLETE_EXIT_CODE,
            id="smaller-reference-workload",
        ),
        pytest.param(
            [*_RFDETR_SHAPES, (1, 300, 1)],
            ["57/204", "111/204", "168/204", "180/204", "192/204", "204/204"],
            "INCOMPLETE: rfdetr",
            ab.INCOMPLETE_EXIT_CODE,
            id="larger-reference-workload",
        ),
    ],
)
def test_main_numbers_the_flat_session_and_keeps_verdict_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reference_rfdetr: list[tuple[int, int, int]],
    expected_counts: list[str],
    rfdetr_verdict: str,
    exit_code: int,
) -> None:
    """The second preset continues one global count that ends at the number of measured records."""
    probes = []

    def workload(run: ab.Run, preset: str) -> list[tuple[int, int, int]]:
        if preset == "rfdetr" and run.revision == REFERENCE:
            return reference_rfdetr
        return sorted(ab.PRESET_SHAPES[preset])

    def count_cases(repo, run, preset, rounds, *, has_count_option, lane):
        probes.append((run, preset, rounds, has_count_option))
        return len(workload(run, preset)) * rounds

    def run_preset(repo, run, preset, rounds, output, rewrite_stderr, *, lane):
        ms = 0.88 if run.revision == CANDIDATE else 1.0
        rows = [
            row
            for shape in workload(run, preset)
            for row in _rounds_of(repo.resolve(), shape, [ms] * rounds, run.revision)
        ]
        _write(output, rows)
        # The child reports the cases it ran, which are the records it wrote.
        line, completed = rewrite_stderr(f"Benchmark cases: {len(rows)}/{len(rows)}\n")
        sys.stderr.write(line)
        return completed

    monkeypatch.setattr(ab.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0, ""))
    monkeypatch.setattr(
        ab, "check_benchmark_compatibility", lambda repo, run, presets, *, lane: run.revision == CANDIDATE
    )
    monkeypatch.setattr(ab, "_count_cases", count_cases)
    monkeypatch.setattr(ab, "run_preset", run_preset)
    assert _main(tmp_path, "rfdetr,wide") == exit_code
    assert probes == [
        (ab.Run("reference", REFERENCE), "rfdetr", ROUNDS, False),
        (ab.Run("candidate", CANDIDATE), "rfdetr", ROUNDS, True),
        (ab.Run("reference", REFERENCE), "wide", ROUNDS, False),
        (ab.Run("candidate", CANDIDATE), "wide", ROUNDS, True),
    ]

    stdout, stderr = capsys.readouterr()
    assert stdout == (tmp_path / "benchmark-ab.txt").read_text()
    assert rfdetr_verdict in stdout
    assert "PASS: wide median ratio 0.880, worst ratio 0.880" in stdout
    labels = ["reference", "candidate", "reference repeat"]
    names = [(preset, label) for preset in ab.PRESETS for label in labels]
    progress = [line for line in stderr.splitlines() if line.startswith("A/B pass ")]
    assert progress == [
        f"A/B pass {index}/6 ({preset}, {label}) · Benchmark cases: {count}"
        for index, ((preset, label), count) in enumerate(zip(names, expected_counts, strict=True), start=1)
    ]
    archived = [json.loads(line) for line in (tmp_path / "benchmark-ab.jsonl").read_text().splitlines()]
    final_done, final_total = progress[-1].rsplit(" ", 1)[1].split("/")
    assert int(final_done) == int(final_total) == sum(record["status"] == "measured" for record in archived)


@pytest.mark.parametrize(
    ("reported", "error", "last_run", "last_status"),
    [
        pytest.param(
            11, "wide (candidate): expected 12 cases, reported 11", "candidate", "ab_pass_failed", id="mismatch"
        ),
        pytest.param(12, None, "reference repeat", "measured", id="match"),
    ],
)
def test_main_checks_the_candidate_pass_case_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: int, error: str | None, last_run: str, last_status: str
) -> None:
    """Reject and archive a reported count mismatch, and finish the comparison when the counts match."""
    _fake_session(monkeypatch, {"wide": dict.fromkeys(ab.PRESET_SHAPES["wide"], 0.88)})
    write_records = ab.run_preset

    def run_preset(repo, run, preset, rounds, output, rewrite_stderr, *, lane):
        write_records(repo, run, preset, rounds, output, rewrite_stderr, lane=lane)
        if run.label == "candidate":
            _, completed = rewrite_stderr(f"Benchmark cases: {reported}/12\n")
            return completed
        return None

    monkeypatch.setattr(ab, "run_preset", run_preset)
    with pytest.raises(ValueError, match=re.escape(error)) if error else nullcontext():
        assert _main(tmp_path, "wide", "--gain-presets=wide") == 0

    archived = [json.loads(line) for line in (tmp_path / "benchmark-ab.jsonl").read_text().splitlines()]
    assert archived[-1]["ab_run"] == last_run
    assert archived[-1]["ab_preset"] == "wide"
    assert archived[-1]["status"] == last_status
    assert archived[-1].get("details", []) == ([error] if error else [])
    assert sum(row["ab_run"] == "candidate" and row["status"] == "measured" for row in archived) == 12


def test_main_refuses_to_start_when_the_candidate_cannot_report_a_case_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One global count needs every preset's size up front, so no pass starts without it."""
    _fake_session(monkeypatch, {preset: dict.fromkeys(ab.PRESET_SHAPES[preset], 0.88) for preset in ab.PRESETS})
    passes = []
    monkeypatch.setattr(
        ab,
        "_count_cases",
        lambda repo, run, preset, rounds, *, has_count_option, lane: (
            54 if preset == "rfdetr" or run.revision == REFERENCE else None
        ),
    )
    monkeypatch.setattr(ab, "run_preset", lambda *args: passes.append(args))
    with pytest.raises(ValueError, match="wide.*--count-cases"):
        _main(tmp_path, "rfdetr,wide")
    assert passes == []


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
        f"{verdict}: wide median ratio {ratio:.3f}, worst ratio {ratio:.3f}"
        in (tmp_path / "benchmark-ab.txt").read_text()
    )


@pytest.mark.parametrize(
    ("gain_presets", "wide_median", "rfdetr_worst", "wide_verdict", "rfdetr_verdict"),
    [
        pytest.param(
            "wide", 0.90, 1.10, "PASS", "PASS: rfdetr median ratio 0.890, worst ratio 1.100", id="wide-at-threshold"
        ),
        pytest.param(
            "wide", 0.91, 1.10, "FAIL", "PASS: rfdetr median ratio 0.890, worst ratio 1.100", id="wide-misses-threshold"
        ),
        pytest.param(
            "wide", 0.90, 1.11, "PASS", "FAIL: rfdetr median ratio 0.890, worst ratio 1.110", id="one-slow-rfdetr-shape"
        ),
        pytest.param("rfdetr,wide", 0.90, 1.11, "PASS", "PASS: rfdetr median ratio 0.890 (gain", id="both-gain"),
        pytest.param(
            "none", 0.96, 1.11, "PASS", "FAIL: rfdetr median ratio 0.890, worst ratio 1.110", id="both-guard-only"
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
    assert f"{wide_verdict}: wide median ratio {wide_median:.3f}" in summary


def test_wide_gain_must_exceed_the_median_absolute_reference_drift() -> None:
    """Equal drift fails even when the candidate meets the ratio threshold."""
    shapes = sorted(ab.PRESET_SHAPES["wide"])
    repeat = dict(zip(shapes, (0.75, 0.875, 1.125, 1.125), strict=True))
    comparison = ab.Comparison("wide", dict.fromkeys(shapes, 0.875), repeat, [])
    assert ab.verdict(comparison, 0.90, 1.03, gain_presets=("wide",)) == (
        "FAIL: wide median ratio 0.875 (gain 12.5%, needs at most 0.90 and more than the drift 12.5%)"
    )


@pytest.mark.parametrize(
    ("ratio", "slowest", "repeat", "gain_presets", "expected"),
    [
        pytest.param(
            1.0204,
            1.0204,
            1.0,
            (),
            "FAIL: wide median ratio 1.0204, worst ratio 1.020 (needs at most 1.02 and 1.10)",
            id="median-just-over-guard",
        ),
        pytest.param(
            1.0,
            1.1004,
            1.0,
            (),
            "FAIL: wide median ratio 1.000, worst ratio 1.1004 (needs at most 1.02 and 1.10)",
            id="worst-just-over-guard",
        ),
        pytest.param(
            0.9004,
            0.9004,
            1.0,
            ("wide",),
            "FAIL: wide median ratio 0.9004 (gain 10.0%, needs at most 0.90 and more than the drift 0.0%)",
            id="median-just-over-gain-threshold",
        ),
        pytest.param(
            0.875,
            0.875,
            0.87504,
            ("wide",),
            "PASS: wide median ratio 0.875 (gain 12.500%, needs at most 0.90 and more than the drift 12.496%)",
            id="gain-just-over-drift",
        ),
    ],
)
def test_verdict_prints_enough_decimals_to_agree_with_itself_at_a_boundary(
    ratio: float, slowest: float, repeat: float, gain_presets: tuple[str, ...], expected: str
) -> None:
    """A measured number that three decimals would move across its limit is printed with more."""
    shapes = sorted(ab.PRESET_SHAPES["wide"])
    candidate = dict.fromkeys(shapes, ratio)
    candidate[shapes[-1]] = slowest
    comparison = ab.Comparison("wide", candidate, dict.fromkeys(shapes, repeat), [])
    assert ab.verdict(comparison, 0.90, 1.10, gain_presets=gain_presets) == expected


def test_verdict_keeps_gain_and_drift_apart_when_they_differ_by_one_step() -> None:
    """A gain one floating-point step over the drift passes, so the two printed percentages must differ."""
    shapes = sorted(ab.PRESET_SHAPES["wide"])
    candidate = dict.fromkeys(shapes, 0.3589999999999979)
    comparison = ab.Comparison("wide", candidate, dict.fromkeys(shapes, 0.358999999999998), [])
    text = ab.verdict(comparison, 0.90, 1.10, gain_presets=("wide",))
    shown = re.search(r"gain ([0-9.]+)%.* drift ([0-9.]+)%", text)
    assert text.startswith("PASS:") and shown, text
    assert Decimal(shown[1]) > Decimal(shown[2]), text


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


@patch.object(ab.subprocess, "run", autospec=True)
def test_historical_benchmark_rejects_unknown_preset_during_preflight(runner, tmp_path: Path) -> None:
    """A historical CLI can support A/B options and lack a requested workload."""
    script = tmp_path / "tests" / "benchmark.py"
    source = tmp_path / "src" / "torch_linear_assignment" / "assignment.py"
    script.parent.mkdir()
    source.parent.mkdir(parents=True)
    script.touch()
    source.touch()
    help_text = (
        "--preset {rfdetr,wide} --backends --validation-modes --dtypes --process-rounds "
        "--expect-implementation --label --output"
    )
    runner.side_effect = [subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 0, stdout=help_text)]
    with pytest.raises(ValueError, match="unsupported presets readme"):
        ab.check_benchmark_compatibility(tmp_path, ab.Run("reference", REFERENCE), ["rfdetr", "readme"])
    assert runner.call_args.args[0][-1] == "--help"
