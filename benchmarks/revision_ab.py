"""Compare warm benchmark medians against a reference revision in one GPU session.

Purpose: Compare revisions on the same host, with a repeat of the reference to show drift.
Scope: Clone the repository and measure each pass in fresh processes. By default, measure
    ``batch_linear_assignment`` with full validation using each revision's own script. With
    ``--call indices``, measure ``batch_linear_assignment_indices`` with the adjacent benchmark script
    and each revision's package source. Use ``--validate off`` to skip host validation readback and error reporting.

Usage:
    python benchmarks/revision_ab.py --reference <sha> --candidate <sha>
    python benchmarks/revision_ab.py --reference <sha> --candidate <sha> --call indices --validate off
Outputs: Write JSONL evidence and print and save per-shape warm time ratios and verdicts. A ratio below
    1.0 means the candidate is faster than the reference.
Failure: Exit zero for measured PASS and FAIL verdicts. Exit with :data:`INCOMPLETE_EXIT_CODE` after
    writing tables for incomplete coverage. Reject unexpected provenance, failed SciPy parity, or a
    failed subprocess, such as a revision whose benchmark lacks the lane's options or call.
Used by: The Modal ``ab`` preset runs this script inside one container.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

#: Repository the revisions are cloned from; the container's checkout carries no ``.git`` directory.
REPO_URL = "https://github.com/Borda/torch-hungarian.git"

#: Label every benchmark record of this script carries, so a record cannot pass for another run's.
RUN_LABEL = "revision-ab"

#: Presets the comparison runs by default.
PRESETS = ("rfdetr", "wide")
DEFAULT_GAIN_PRESETS = ("rfdetr",)

#: Limits for a preset that need not gain: strict on its median ratio, looser on its slowest shape,
#: because a single shape moves far more between sessions than the median does.
DEFAULT_MEDIAN_GUARD = 1.02
DEFAULT_GUARD = 1.10

#: The workload each gated preset must cover before a verdict can pass. It is defined here, not read
#: from the measured revision's script, because an old or altered revision could silently shrink its own
#: preset and every pass would then omit the same shapes. ``test_benchmark.py`` pins it to the script.
PRESET_SHAPES: dict[str, frozenset[tuple[int, int, int]]] = {
    "rfdetr": frozenset((batch, 300, tasks) for batch in (52, 208, 624) for tasks in (1, 2, 5, 10, 20, 30)),
    "wide": frozenset({(208, 300, 300), (208, 300, 600), (208, 512, 512), (832, 300, 60)}),
}

#: Exit code when a comparison lacks full matched shape coverage, so the run cannot support a verdict.
#: It differs from 1 (an uncaught error) and 2 (a command-line error).
INCOMPLETE_EXIT_CODE = 3

#: Relative tolerance between a record's aggregate warm median and the median recomputed from its rounds.
_AGGREGATE_REL_TOL = 1e-9

#: Environment variables that would point the harness at another checkout or revision.
_FOREIGN_ENVIRONMENT = ("TLA_BENCHMARK_SOURCE_PATH", "TLA_BENCHMARK_GIT_REVISION", "TLA_BENCHMARK_CHECKOUT")

Shape = tuple[int, int, int]
_PACKAGE_SOURCE = Path("src/torch_linear_assignment/assignment.py")


class BenchmarkLane(NamedTuple):
    """The backend, validation mode, and optional shared script for the whole session."""

    backend: str
    validation: str
    harness: Path | None = None

    def script(self) -> str:
        """Return the shared script path or the revision's own checkout-relative script."""
        return "benchmarks/benchmark.py" if self.harness is None else str(self.harness)


_ASSIGNMENT_LANE = BenchmarkLane("public_cuda", "full")


class Run(NamedTuple):
    """One benchmark pass: a human label and the full commit it measures."""

    label: str
    revision: str


def build_runs(reference: str, candidate: str, extra_candidates: tuple[str, ...] = ()) -> list[Run]:
    """Order the passes so the repeat of the reference runs last and shows the drift over the session.

    ``extra_candidates`` are further revisions measured in the same session, such as the commits between a
    release and a candidate when looking for the change that slowed a call down.
    """
    extras = [Run(f"candidate {revision[:7]}", revision) for revision in extra_candidates]
    return [Run("reference", reference), Run("candidate", candidate), *extras, Run("reference repeat", reference)]


def _build_passes(presets: list[str], runs: list[Run]) -> list[tuple[str, int, Run]]:
    """Plan the flat session with a stable pass index within each preset's artifacts."""
    return [(preset, index, run) for preset in presets for index, run in enumerate(runs)]


def _is_positive_time(value: object) -> bool:
    """Return whether ``value`` is a finite positive number of milliseconds, never a bool or a string."""
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _check_record(record: object, revision: str, repo: Path, rounds: int, path: Path, lane: BenchmarkLane) -> None:
    """Raise unless a record is a clean, exact, isolated measurement of the revision and lane."""
    if not isinstance(record, dict) or record.get("record_type") != "case" or record.get("status") != "measured":
        raise ValueError(f"Non-measured record in {path}")
    source = record["run_metadata"]["source"]
    stats = record["process_statistics"]
    checks = {
        "revision": source["benchmark_git_revision"] == revision,
        "label": record["run_label"] == RUN_LABEL,
        "lane": (record["backend"], record["validation_mode"]) == (lane.backend, lane.validation),
        "dtype": record["input_dtype"] == "float32",
        "isolation": record["process_isolated"] is True,
        "clean checkout": source["benchmark_git_dirty"] == "clean",
        "benchmark path": Path(source["benchmark_path"]) == (repo / lane.script()).resolve(),
        "package origin": Path(source["assignment_module_origin"]) == (repo / _PACKAGE_SOURCE).resolve(),
        "implementation": record.get("implementation") == "triton",
        "parity": record["parity"].get("exact") is True,
        "rounds": stats["status"] == "measured" and stats["rounds"] == list(range(rounds)),
        "median": _is_positive_time(stats["warm_median_ms"]["median"]),
        "round median": _is_positive_time(record["timing"]["warm_ms"]["median"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Unexpected provenance or incomplete rounds in {path}: {', '.join(failed)}")


def _round_medians(records: list[dict]) -> dict[Shape, list[float]]:
    """Group each round's own warm median by shape; the benchmark aggregates exactly these values."""
    rounds: dict[Shape, list[float]] = {}
    for record in records:
        rounds.setdefault(shape_of(record), []).append(record["timing"]["warm_ms"]["median"])
    return rounds


def _same_samples(samples: object, expected: list[float]) -> bool:
    """Return whether ``samples`` holds the ``expected`` per-round medians in any order."""
    if not isinstance(samples, list) or len(samples) != len(expected):
        return False
    pairs = zip(sorted(samples), sorted(expected))
    return all(
        _is_positive_time(sample) and math.isclose(sample, value, rel_tol=_AGGREGATE_REL_TOL) for sample, value in pairs
    )


def _check_aggregates(records: list[dict], path: Path) -> None:
    """Raise unless every row of a shape carries the aggregate of that shape's own per-round medians.

    Each round's row repeats the shape's aggregate. A row whose aggregate came from other rounds would
    otherwise decide the verdict whenever it happened to be read last.
    """
    rounds = _round_medians(records)
    for record in records:
        shape = shape_of(record)
        aggregate = record["process_statistics"]["warm_median_ms"]
        expected = statistics.median(rounds[shape])
        median_agrees = math.isclose(aggregate["median"], expected, rel_tol=_AGGREGATE_REL_TOL)
        if not median_agrees or not _same_samples(aggregate.get("samples"), rounds[shape]):
            raise ValueError(
                f"Process statistics in {path} disagree with the per-round warm medians of shape {shape}, "
                f"round {record['process_round']}"
            )


def validated_records(
    path: Path, revision: str, repo: Path, rounds: int, *, lane: BenchmarkLane = _ASSIGNMENT_LANE
) -> list[dict]:
    """Read a benchmark result and refuse it unless every case has all rounds from the expected checkout.

    Args:
        path: JSONL file written by the lane's benchmark script.
        revision: Full commit the records must be bound to.
        repo: Checkout the package must have been imported from.
        rounds: Number of fresh-process rounds every case must have.
        lane: Backend, validation mode, and script the records must match.

    Returns:
        The parsed records.

    Raises:
        ValueError: A record is not a clean exact measurement, a case lacks a round or repeats one, or a
            row's aggregate warm median disagrees with the per-round medians of its shape.
    """
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No records in {path}")
    seen: set[tuple[Shape, int]] = set()
    for record in records:
        _check_record(record, revision, repo, rounds, path, lane)
        key = (shape_of(record), record["process_round"])
        if key in seen:
            raise ValueError(f"Duplicate case round in {path}: {key}")
        seen.add(key)
    shapes = {shape for shape, _ in seen}
    if seen != {(shape, round_) for shape in shapes for round_ in range(rounds)}:
        raise ValueError(f"Some case in {path} lacks a round: {len(seen)} records for {len(shapes)} shapes")
    _check_aggregates(records, path)
    return records


def shape_of(record: dict) -> Shape:
    """Return ``(batch, workers, tasks)`` of a record."""
    shape = record["shape"]
    return shape["batch"], shape["workers"], shape["tasks"]


def warm_medians(records: list[dict]) -> dict[Shape, float]:
    """Return each shape's median warm time in milliseconds across the process rounds.

    The median is recomputed from every round's own warm median, so it does not depend on the order of
    the rows. :func:`validated_records` has already checked it against each row's aggregate.
    """
    return {shape: statistics.median(values) for shape, values in _round_medians(records).items()}


def measurement_protocols(records: list[dict]) -> dict[Shape, dict]:
    """Collect comparable workload and timing fields for each shape and check round agreement."""
    protocols = {}
    for record in records:
        shape = shape_of(record)
        try:
            warm = record["timing"]["warm_ms"]
            scope = record["measurement_scope"]
            # The order of the scope labels carries no meaning.
            scope = {**scope, "included": sorted(scope["included"]), "excluded": sorted(scope["excluded"])}
            protocol = {
                "input_sha256": record["input_sha256"],
                "seed": record["seed"],
                "measurement_scope": scope,
                "warmup": warm["warmup"],
                "repetitions": warm["n"],
                "timer": warm["timer"],
            }
            if not isinstance(protocol["input_sha256"], str) or not re.fullmatch(
                r"[a-f0-9]{64}", protocol["input_sha256"]
            ):
                raise ValueError(f"Missing or invalid input digest for shape {shape}")
            if any(value is None for value in protocol.values()):
                raise ValueError(f"Incomplete measurement protocol for shape {shape}")
        except KeyError as error:
            raise ValueError(f"Missing measurement protocol field {error} for shape {shape}") from error
        if protocols.setdefault(shape, protocol) != protocol:
            raise ValueError(f"Process rounds measured different inputs or timing settings for shape {shape}")
    return protocols


def check_matching_protocols(reference: dict[Shape, dict], other: dict[Shape, dict], preset: str, label: str) -> None:
    """Reject differing measurement settings where the two passes measured a common shape."""
    for shape in sorted(reference.keys() & other.keys()):
        different = [key for key, value in reference[shape].items() if other[shape][key] != value]
        if different:
            joined = ", ".join(different)
            raise ValueError(f"{preset} {label} differs from the reference for shape {shape}: {joined}")


class Comparison(NamedTuple):
    """Per-shape ratios of the candidate and of the reference repeat to the reference."""

    preset: str
    candidate: dict[Shape, float]
    repeat: dict[Shape, float]
    skipped: list[Shape]
    label: str = "candidate"


def compare(
    preset: str,
    reference: dict[Shape, float],
    candidate: dict[Shape, float],
    repeat: dict[Shape, float],
    label: str = "candidate",
) -> Comparison:
    """Divide the candidate's and the repeat's medians by the reference's, on the shapes all three share.

    Revisions that share no shape give a comparison without ratios, which :func:`is_complete` rejects, so
    the run still writes its table and ends INCOMPLETE.

    Raises:
        ValueError: The repeat measured other shapes than the reference, which would mean two passes of the
            same revision disagree on the preset.
    """
    if set(reference) != set(repeat):
        raise ValueError(f"The reference and its repeat measured different shapes for {preset}")
    common = sorted(set(reference) & set(candidate))
    skipped = sorted(set(reference) ^ set(candidate))
    return Comparison(
        preset,
        {shape: candidate[shape] / reference[shape] for shape in common},
        {shape: repeat[shape] / reference[shape] for shape in common},
        skipped,
        label,
    )


def missing_shapes(comparison: Comparison) -> list[Shape]:
    """Shapes of the preset's workload that the comparison lacks, plus compared shapes outside it.

    An unknown preset has no workload, so every compared shape is outside it.
    """
    return sorted(PRESET_SHAPES.get(comparison.preset, frozenset()) ^ set(comparison.candidate))


def is_complete(comparison: Comparison) -> bool:
    """Return whether the comparison covers exactly its preset's workload, so it can support a verdict."""
    return bool(comparison.candidate) and not comparison.skipped and not missing_shapes(comparison)


def verdict(
    comparison: Comparison,
    gain_threshold: float,
    guard: float,
    gain_presets: tuple[str, ...] = DEFAULT_GAIN_PRESETS,
    median_guard: float = DEFAULT_MEDIAN_GUARD,
) -> str:
    """State whether a comparison meets its preset's gain or guard requirement.

    Each preset in ``gain_presets`` must show a gain that exceeds the median absolute per-shape reference
    drift. All other presets, or every preset when ``gain_presets`` is empty, must keep the median candidate
    ratio within ``median_guard`` and the worst one within ``guard``. A subset of any preset's workload,
    whether the passes disagree or all omit the same shapes, only supports a diagnostic table.
    """
    if not is_complete(comparison):
        return f"INCOMPLETE: {comparison.preset} lacks full matched shape coverage"
    median = statistics.median(comparison.candidate.values())
    if comparison.preset in gain_presets:
        drift = statistics.median(abs(ratio - 1.0) for ratio in comparison.repeat.values())
        gain = 1.0 - median
        passed = median <= gain_threshold and gain > drift
        return (
            f"{'PASS' if passed else 'FAIL'}: {comparison.preset} median ratio {median:.4f} "
            f"(gain {gain:.2%}, needs at most {gain_threshold:.4f} and more than the drift {drift:.2%})"
        )
    worst = max(comparison.candidate.values())
    passed = median <= median_guard and worst <= guard
    return (
        f"{'PASS' if passed else 'FAIL'}: {comparison.preset} median ratio {median:.4f}, "
        f"worst ratio {worst:.4f} (needs at most {median_guard:.4f} and {guard:.4f})"
    )


def format_comparison(
    comparison: Comparison,
    gain_threshold: float,
    guard: float,
    gain_presets: tuple[str, ...] = DEFAULT_GAIN_PRESETS,
    median_guard: float = DEFAULT_MEDIAN_GUARD,
    *,
    lane: BenchmarkLane = _ASSIGNMENT_LANE,
) -> str:
    """Render one preset's per-shape ratios, the summary line and the verdict as plain text."""
    which = "" if comparison.label == "candidate" else f" ({comparison.label})"
    lane_label = f"{lane.backend}/{lane.validation}"
    lines = [f"Preset {comparison.preset}{which}, {lane_label}: median warm time, ratio to the reference", ""]
    lines.append(f"{'batch x workers x tasks':<26}{'candidate':>11}{'repeat':>9}")
    for shape in sorted(comparison.candidate):
        label = " x ".join(str(part) for part in shape)
        lines.append(f"{label:<26}{comparison.candidate[shape]:>11.3f}{comparison.repeat[shape]:>9.3f}")
    if comparison.candidate:
        candidate, repeat = comparison.candidate.values(), comparison.repeat.values()
        lines.append(f"{'median':<26}{statistics.median(candidate):>11.3f}{statistics.median(repeat):>9.3f}")
        lines.append(f"{'worst':<26}{max(candidate):>11.3f}{max(repeat):>9.3f}")
    else:
        lines.append("No shape is measured by both revisions")
    if comparison.skipped:
        shapes = ", ".join(" x ".join(map(str, shape)) for shape in comparison.skipped)
        lines.append(f"Shapes measured by only one revision: {shapes}")
    if missing := missing_shapes(comparison):
        shapes = ", ".join(" x ".join(map(str, shape)) for shape in missing)
        lines.append(f"Shapes outside the {comparison.preset} workload or missing from it: {shapes}")
    lines.append(verdict(comparison, gain_threshold, guard, gain_presets, median_guard))
    return "\n".join(lines)


def _checkout_benchmark(repo: Path, run: Run, lane: BenchmarkLane = _ASSIGNMENT_LANE) -> dict[str, str]:
    """Select the revision, prioritizing its package imports and binding shared-harness provenance to it."""
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", run.revision], check=True)
    environment = {key: value for key, value in os.environ.items() if key not in _FOREIGN_ENVIRONMENT}
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo / "src"), environment.get("PYTHONPATH", "")]))
    if lane.harness is not None:
        environment["TLA_BENCHMARK_CHECKOUT"] = str(repo)
    return environment


def run_preset(
    repo: Path, run: Run, preset: str, rounds: int, output: Path, *, lane: BenchmarkLane = _ASSIGNMENT_LANE
) -> None:
    """Measure one preset with the lane's script and the revision's package; the child's output passes through.

    Raises:
        subprocess.CalledProcessError: The child failed.
    """
    environment = _checkout_benchmark(repo, run, lane)
    command = [
        sys.executable,
        lane.script(),
        f"--preset={preset}",
        f"--backends={lane.backend}",
        f"--validation-modes={lane.validation}",
        "--dtypes=float32",
        f"--process-rounds={rounds}",
        "--expect-implementation=triton",
        f"--label={RUN_LABEL}",
        f"--output={output}",
    ]
    subprocess.run(command, cwd=repo, env=environment, check=True)


def _archive_pass(combined: Path, output: Path, run: Run, preset: str, error: Exception | None) -> None:
    """Save both available records and failure context before the scratch files disappear."""
    identity = {"ab_run": run.label, "ab_revision": run.revision, "ab_preset": preset}
    with combined.open("a", encoding="utf-8") as destination:
        if output.is_file():
            for line in output.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = None
                if not isinstance(record, dict):
                    record = {"status": "invalid_record", "raw_record": line}
                destination.write(json.dumps({**record, **identity}) + "\n")
        if error is not None:
            destination.write(json.dumps({"status": "ab_pass_failed", "details": [str(error)], **identity}) + "\n")


def _positive_finite_number(text: str) -> float:
    """Parse a ratio limit as a positive finite number; NaN, an infinity or a value of zero or less is no limit."""
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a positive finite number, got {text!r}") from error
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive finite number, got {text!r}")
    return value


def _positive_integer(text: str) -> int:
    """Parse a number of fresh-process rounds, which must be at least one to measure anything."""
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from error
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def _parse_gain_presets(parser: argparse.ArgumentParser, selection: str, presets: tuple[str, ...]) -> tuple[str, ...]:
    """Validate the gain requirements against the selected workloads."""
    if selection == "none":
        return ()
    gain_presets = tuple(filter(None, selection.split(",")))
    if "none" in gain_presets:
        parser.error("--gain-presets=none must be used alone")
    if not gain_presets:
        parser.error("--gain-presets must name at least one preset")
    if unsupported := sorted(set(gain_presets) - set(PRESET_SHAPES)):
        parser.error(f"--gain-presets accepts only {', '.join(PRESET_SHAPES)}; unsupported: {', '.join(unsupported)}")
    if len(set(gain_presets)) != len(gain_presets):
        parser.error("--gain-presets names a preset more than once")
    if not set(gain_presets) <= set(presets):
        parser.error("--gain-presets must be a subset of --presets")
    return gain_presets


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", required=True, help="full commit of the revision to compare against")
    parser.add_argument("--candidate", required=True, help="full commit of the revision under test")
    parser.add_argument(
        "--call", choices=("assignment", "indices"), default="assignment", help="public call to measure"
    )
    parser.add_argument(
        "--validate", choices=("full", "off"), default="full", help="validation mode for the public call"
    )
    parser.add_argument(
        "--extra-candidates",
        default="",
        help="comma-separated full commits measured in the same session, after the candidate",
    )
    parser.add_argument(
        "--presets",
        default=",".join(PRESETS),
        help=f"comma-separated subset of {','.join(PRESETS)} to compare",
    )
    parser.add_argument("--process-rounds", type=_positive_integer, default=3)
    parser.add_argument(
        "--gain-presets",
        default=",".join(DEFAULT_GAIN_PRESETS),
        help="comma-separated subset of --presets that must show a gain, or 'none' for a guard-only run "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--gain-threshold",
        type=_positive_finite_number,
        default=0.90,
        help="largest median ratio that counts as a gain",
    )
    parser.add_argument(
        "--median-guard",
        type=_positive_finite_number,
        default=DEFAULT_MEDIAN_GUARD,
        help="largest median ratio any other preset may show (default: %(default)s)",
    )
    parser.add_argument(
        "--guard",
        type=_positive_finite_number,
        default=DEFAULT_GUARD,
        help="largest single-shape ratio any other preset may show (default: %(default)s)",
    )
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--output-dir", type=Path, default=Path("test-outputs"))
    arguments = parser.parse_args(argv)
    if arguments.validate == "off" and arguments.call != "indices":
        parser.error("--validate off requires --call indices")
    if len(arguments.reference) != 40 or len(arguments.candidate) != 40:
        parser.error("--reference and --candidate must be full 40-character commits")
    arguments.extra_candidates = tuple(filter(None, arguments.extra_candidates.split(",")))
    if any(len(revision) != 40 for revision in arguments.extra_candidates):
        parser.error("--extra-candidates must be full 40-character commits")
    # Only a preset with a fixed workload can reach a verdict, so any other would always end INCOMPLETE.
    arguments.presets = tuple(filter(None, arguments.presets.split(",")))
    if not arguments.presets:
        parser.error("--presets must name at least one preset")
    if unsupported := sorted(set(arguments.presets) - set(PRESET_SHAPES)):
        parser.error(f"--presets accepts only {', '.join(PRESET_SHAPES)}; unsupported: {', '.join(unsupported)}")
    if len(set(arguments.presets)) != len(arguments.presets):
        parser.error("--presets names a preset more than once")
    arguments.gain_presets = _parse_gain_presets(parser, arguments.gain_presets, arguments.presets)
    return arguments


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, write the records and the summary, and return the exit code.

    Returns:
        0 when every comparison reached a PASS or FAIL verdict, or :data:`INCOMPLETE_EXIT_CODE` when any
        comparison lacks full matched shape coverage. Invalid evidence raises instead.

    Examples:
        Run both default workloads and save their summary and JSONL::

            python benchmarks/revision_ab.py --reference <sha> --candidate <sha>
    """
    arguments = parse_arguments(argv)
    lane = _ASSIGNMENT_LANE
    if arguments.call == "indices":
        lane = BenchmarkLane("public_indices", arguments.validate, Path(__file__).with_name("benchmark.py").resolve())
    runs = build_runs(arguments.reference, arguments.candidate, arguments.extra_candidates)
    presets = list(arguments.presets)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = arguments.output_dir / "benchmark-ab.txt"
    combined = arguments.output_dir / "benchmark-ab.jsonl"
    summary_path.unlink(missing_ok=True)
    combined.write_text("", encoding="utf-8")
    sections = []
    incomplete = []
    with tempfile.TemporaryDirectory(prefix="torch-hungarian-ab-") as scratch:
        directory = Path(scratch)
        repo = directory / "repo"
        subprocess.run(["git", "clone", "-q", arguments.repo_url, str(repo)], check=True)
        passes = _build_passes(presets, runs)
        preset_records = []
        for pass_number, (preset, index, run) in enumerate(passes, start=1):
            print(f"A/B pass {pass_number}/{len(passes)} ({preset}, {run.label})", file=sys.stderr, flush=True)
            output = directory / f"ab-{preset}-{index}-{run.revision[:12]}.jsonl"
            try:
                run_preset(repo, run, preset, arguments.process_rounds, output, lane=lane)
                records = validated_records(output, run.revision, repo, arguments.process_rounds, lane=lane)
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
                _archive_pass(combined, output, run, preset, error)
                raise
            _archive_pass(combined, output, run, preset, None)
            preset_records.append(records)

            # Finish each preset's comparisons before the next preset can fail or start measuring.
            if index != len(runs) - 1:
                continue
            protocols = [measurement_protocols(records) for records in preset_records]
            for other, protocol in zip(runs[1:], protocols[1:], strict=True):
                check_matching_protocols(protocols[0], protocol, preset, other.label)
            medians = [warm_medians(records) for records in preset_records]
            for position in range(1, len(runs) - 1):
                comparison = compare(preset, medians[0], medians[position], medians[-1], runs[position].label)
                sections.append(
                    format_comparison(
                        comparison,
                        arguments.gain_threshold,
                        arguments.guard,
                        arguments.gain_presets,
                        arguments.median_guard,
                        lane=lane,
                    )
                )
                if not is_complete(comparison):
                    incomplete.append(f"{preset} ({runs[position].label})")
            summary_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
            preset_records.clear()
    print("\n\n".join(sections))
    if incomplete:
        print(f"INCOMPLETE: no verdict for {', '.join(incomplete)}; see {summary_path}", file=sys.stderr)
        return INCOMPLETE_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main())
