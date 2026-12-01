"""Tests for the same-session revision comparison; none needs a GPU."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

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
    repo: Path, revision: str, shape: tuple[int, int, int], round_: int, median: float = 1.0, **changes
) -> dict:
    """Build one benchmark record that passes every provenance check unless ``changes`` break one."""
    record = {
        "record_type": "case",
        "status": "measured",
        "run_label": ab.RUN_LABEL,
        "backend": ab.BACKEND,
        "validation_mode": ab.VALIDATION,
        "input_dtype": "float32",
        "process_isolated": True,
        "implementation": "triton",
        "parity": {"exact": True},
        "process_round": round_,
        "shape": dict(zip(("batch", "workers", "tasks"), shape)),
        "run_metadata": {
            "source": {
                "benchmark_git_revision": revision,
                "benchmark_git_dirty": "clean",
                "benchmark_path": str(repo / "benchmarks/benchmark.py"),
                "assignment_module_origin": str(repo / "src/torch_linear_assignment/assignment.py"),
            }
        },
        "process_statistics": {
            "status": "measured",
            "rounds": list(range(ROUNDS)),
            "warm_median_ms": {"median": median},
        },
    }
    record.update(changes)
    return record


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


def test_compare_rejects_disagreeing_passes() -> None:
    """The reference and its repeat must measure the same shapes, and the revisions must share one."""
    with pytest.raises(ValueError, match="different shapes"):
        ab.compare("rfdetr", {(1, 1, 1): 1.0}, {(1, 1, 1): 1.0}, {(1, 1, 2): 1.0})
    with pytest.raises(ValueError, match="No shape"):
        ab.compare("rfdetr", {(1, 1, 1): 1.0}, {(1, 1, 2): 1.0}, {(1, 1, 1): 1.0})


def _comparison(preset: str, candidate: float, repeat: float = 1.0) -> object:
    shapes = [(1, 300, 1), (1, 300, 2), (1, 300, 3)]
    return ab.Comparison(preset, dict.fromkeys(shapes, candidate), dict.fromkeys(shapes, repeat), [])


def test_verdict_requires_a_gain_above_the_threshold_and_the_drift() -> None:
    """A 12% gain passes; a 7% gain misses the threshold; a gain no larger than the drift is not a gain."""
    assert ab.verdict(_comparison("rfdetr", 0.88), 0.90, 1.03).startswith("PASS")
    assert ab.verdict(_comparison("rfdetr", 0.93), 0.90, 1.03).startswith("FAIL")
    assert ab.verdict(_comparison("rfdetr", 0.88, repeat=1.15), 0.90, 1.03).startswith("FAIL")


def test_verdict_for_the_guard_preset_looks_at_the_worst_shape() -> None:
    """Nothing outside the gated preset may slow down by more than the guard."""
    assert ab.verdict(_comparison("wide", 1.02), 0.90, 1.03).startswith("PASS")
    slow = ab.Comparison("wide", {(1, 1, 1): 0.9, (1, 1, 2): 1.05}, {(1, 1, 1): 1.0, (1, 1, 2): 1.0}, [])
    assert ab.verdict(slow, 0.90, 1.03).startswith("FAIL")


def test_format_comparison_lists_shapes_summary_and_verdict() -> None:
    """The text a reader sees names every shape, the median, the worst ratio and the verdict."""
    text = ab.format_comparison(_comparison("rfdetr", 0.88), 0.90, 1.03)
    assert "1 x 300 x 2" in text
    assert "median" in text and "worst" in text and "PASS: rfdetr" in text


def test_parse_arguments_requires_full_commits() -> None:
    """A short commit could name a different object later, so the command line refuses it."""
    with pytest.raises(SystemExit):
        ab.parse_arguments(["--reference=abc1234", f"--candidate={CANDIDATE}"])
    arguments = ab.parse_arguments([f"--reference={REFERENCE}", f"--candidate={CANDIDATE}"])
    assert arguments.process_rounds == 3 and arguments.presets == "rfdetr,wide"


@pytest.mark.parametrize(
    ("present", "expected"),
    [
        pytest.param(["benchmarks/benchmark.py"], "benchmarks/benchmark.py", id="current-layout"),
        pytest.param(["tests/benchmark.py"], "tests/benchmark.py", id="release-0.1.0-layout"),
        pytest.param(["benchmarks/benchmark.py", "tests/benchmark.py"], "benchmarks/benchmark.py", id="newest-wins"),
        pytest.param([], "benchmarks/benchmark.py", id="neither-defaults-to-current"),
    ],
)
def test_benchmark_script_finds_the_layout_of_each_revision(tmp_path: Path, present: list[str], expected: str) -> None:
    """The comparison must run revisions that predate the benchmarks directory, such as the release 0.1.0."""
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
    calls = []
    monkeypatch.setattr(ab.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    ab.run_preset(tmp_path, ab.Run("reference", REFERENCE), "rfdetr", 3, tmp_path / "out.jsonl")
    assert calls[1][0][1] == "tests/benchmark.py"


def test_run_preset_checks_out_the_revision_and_runs_from_its_own_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The benchmark must import the checkout's package, and no environment may point it elsewhere."""
    calls = []
    monkeypatch.setenv("TLA_BENCHMARK_SOURCE_PATH", "/elsewhere")
    monkeypatch.setenv("TLA_BENCHMARK_GIT_REVISION", "stale")
    monkeypatch.setattr(ab.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    ab.run_preset(tmp_path, ab.Run("candidate", CANDIDATE), "rfdetr", 3, tmp_path / "out.jsonl")
    checkout, benchmark = calls
    assert checkout[0][-3:] == ["-q", "--detach", CANDIDATE]
    command, kwargs = benchmark
    assert command[1:3] == ["benchmarks/benchmark.py", "--preset=rfdetr"]
    assert f"--backends={ab.BACKEND}" in command
    assert f"--validation-modes={ab.VALIDATION}" in command
    assert f"--output={tmp_path / 'out.jsonl'}" in command
    assert kwargs["cwd"] == tmp_path
    assert kwargs["env"]["PYTHONPATH"].split(":")[0] == str(tmp_path / "src")
    assert "TLA_BENCHMARK_SOURCE_PATH" not in kwargs["env"] and "TLA_BENCHMARK_GIT_REVISION" not in kwargs["env"]
