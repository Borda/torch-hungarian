"""Compare one revision's warm benchmark medians with a reference revision in a single GPU session.

A speed comparison is only valid when both revisions ran on the same host, one after another, with a
repeat of the reference to show the drift. This script clones the repository, checks out the reference,
the candidate and the reference again, runs the benchmark presets for each in fresh processes, checks
every record's provenance and exact SciPy parity, and prints the per-shape ratios with a gate verdict.

The measured call is the public call with full validation, because it is what every user gets without
a code change. A ratio below 1.0 means the candidate is faster than the reference.

Usage:
    python benchmarks/revision_ab.py --reference <sha> --candidate <sha>
    python benchmarks/revision_ab.py --reference <sha> --candidate <sha> --presets rfdetr --process-rounds 3

The Modal lane runs this inside one container: ``modal run .modal/test_runner.py --benchmark-preset ab
--ab-reference <sha>``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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

#: Presets the comparison runs; the first is where the gain is gated, the second where nothing may slow down.
PRESETS = ("rfdetr", "wide")

#: The lane that is compared: the public call with full validation.
BACKEND = "public_cuda"
VALIDATION = "full"

#: Environment variables that would point the harness at another checkout or revision.
_FOREIGN_ENVIRONMENT = ("TLA_BENCHMARK_SOURCE_PATH", "TLA_BENCHMARK_GIT_REVISION")

#: Where a revision keeps its benchmark script, newest layout first. Revisions up to the release 0.1.0
#: kept it under ``tests/``, and the comparison must still run them.
_BENCHMARK_SCRIPTS = ("benchmarks/benchmark.py", "tests/benchmark.py")

Shape = tuple[int, int, int]


def benchmark_script(repo: Path) -> str:
    """Return the path, relative to ``repo``, of the benchmark script that checkout carries.

    Args:
        repo: Checkout of one revision.

    Returns:
        The first of the known locations that exists, or the current one when none does.
    """
    return next((script for script in _BENCHMARK_SCRIPTS if (repo / script).is_file()), _BENCHMARK_SCRIPTS[0])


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


def _check_record(record: object, revision: str, repo: Path, rounds: int, path: Path) -> None:
    """Raise unless one benchmark record is a clean, exact, isolated measurement of ``revision``."""
    if not isinstance(record, dict) or record.get("record_type") != "case" or record.get("status") != "measured":
        raise ValueError(f"Non-measured record in {path}")
    source = record["run_metadata"]["source"]
    stats = record["process_statistics"]
    median = stats["warm_median_ms"]["median"]
    checks = {
        "revision": source["benchmark_git_revision"] == revision,
        "label": record["run_label"] == RUN_LABEL,
        "lane": (record["backend"], record["validation_mode"]) == (BACKEND, VALIDATION),
        "dtype": record["input_dtype"] == "float32",
        "isolation": record["process_isolated"] is True,
        "clean checkout": source["benchmark_git_dirty"] == "clean",
        "benchmark path": Path(source["benchmark_path"]) == (repo / benchmark_script(repo)).resolve(),
        "package origin": Path(source["assignment_module_origin"])
        == (repo / "src/torch_linear_assignment/assignment.py").resolve(),
        "implementation": record.get("implementation") == "triton",
        "parity": record["parity"].get("exact") is True,
        "rounds": stats["status"] == "measured" and stats["rounds"] == list(range(rounds)),
        "median": type(median) in (int, float) and math.isfinite(median) and median > 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Unexpected provenance or incomplete rounds in {path}: {', '.join(failed)}")


def validated_records(path: Path, revision: str, repo: Path, rounds: int) -> list[dict]:
    """Read a benchmark result and refuse it unless every case has all rounds from the expected checkout.

    Args:
        path: JSONL file written by the checkout's benchmark script.
        revision: Full commit the records must be bound to.
        repo: Checkout the benchmark and the package must have been imported from.
        rounds: Number of fresh-process rounds every case must have.

    Returns:
        The parsed records.

    Raises:
        ValueError: A record is not a clean exact measurement, or a case lacks a round or repeats one.
    """
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No records in {path}")
    seen: set[tuple[Shape, int]] = set()
    for record in records:
        _check_record(record, revision, repo, rounds, path)
        key = (shape_of(record), record["process_round"])
        if key in seen:
            raise ValueError(f"Duplicate case round in {path}: {key}")
        seen.add(key)
    shapes = {shape for shape, _ in seen}
    if seen != {(shape, round_) for shape in shapes for round_ in range(rounds)}:
        raise ValueError(f"Some case in {path} lacks a round: {len(seen)} records for {len(shapes)} shapes")
    return records


def shape_of(record: dict) -> Shape:
    """Return ``(batch, workers, tasks)`` of a record."""
    shape = record["shape"]
    return shape["batch"], shape["workers"], shape["tasks"]


def warm_medians(records: list[dict]) -> dict[Shape, float]:
    """Return each shape's median warm time in milliseconds across the process rounds."""
    return {shape_of(r): r["process_statistics"]["warm_median_ms"]["median"] for r in records}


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

    Raises:
        ValueError: No shape is common to the three passes, or the repeat measured other shapes than the
            reference, which would mean two passes of the same revision disagree on the preset.
    """
    if set(reference) != set(repeat):
        raise ValueError(f"The reference and its repeat measured different shapes for {preset}")
    common = sorted(set(reference) & set(candidate))
    if not common:
        raise ValueError(f"No shape of preset {preset} is measured by both revisions")
    skipped = sorted(set(reference) ^ set(candidate))
    return Comparison(
        preset,
        {shape: candidate[shape] / reference[shape] for shape in common},
        {shape: repeat[shape] / reference[shape] for shape in common},
        skipped,
        label,
    )


def verdict(comparison: Comparison, gain_threshold: float, guard: float) -> str:
    """State whether a comparison passes: a gain on the gated preset, no slowdown on the guard preset.

    The gated preset (the first one) passes when the median ratio is at most ``gain_threshold`` and the gain
    is larger than the drift of the reference repeat. Every other preset passes when no shape is above
    ``guard``.
    """
    median = statistics.median(comparison.candidate.values())
    drift = abs(statistics.median(comparison.repeat.values()) - 1.0)
    if comparison.preset == PRESETS[0]:
        gain = 1.0 - median
        passed = median <= gain_threshold and gain > drift
        return (
            f"{'PASS' if passed else 'FAIL'}: {comparison.preset} median ratio {median:.3f} "
            f"(gain {gain * 100:.1f}%, needs at most {gain_threshold:.2f} and more than the drift {drift * 100:.1f}%)"
        )
    worst = max(comparison.candidate.values())
    return f"{'PASS' if worst <= guard else 'FAIL'}: {comparison.preset} worst ratio {worst:.3f} (needs at most {guard:.2f})"


def format_comparison(comparison: Comparison, gain_threshold: float, guard: float) -> str:
    """Render one preset's per-shape ratios, the summary line and the verdict as plain text."""
    which = "" if comparison.label == "candidate" else f" ({comparison.label})"
    lines = [f"Preset {comparison.preset}{which}, {BACKEND}/{VALIDATION}: median warm time, ratio to the reference", ""]
    lines.append(f"{'batch x workers x tasks':<26}{'candidate':>11}{'repeat':>9}")
    for shape in sorted(comparison.candidate):
        label = " x ".join(str(part) for part in shape)
        lines.append(f"{label:<26}{comparison.candidate[shape]:>11.3f}{comparison.repeat[shape]:>9.3f}")
    candidate, repeat = comparison.candidate.values(), comparison.repeat.values()
    lines.append(f"{'median':<26}{statistics.median(candidate):>11.3f}{statistics.median(repeat):>9.3f}")
    lines.append(f"{'worst':<26}{max(candidate):>11.3f}{max(repeat):>9.3f}")
    if comparison.skipped:
        lines.append(f"Shapes measured by only one revision, not compared: {len(comparison.skipped)}")
    lines.append(verdict(comparison, gain_threshold, guard))
    return "\n".join(lines)


def run_preset(repo: Path, run: Run, preset: str, rounds: int, output: Path) -> None:
    """Check out ``run.revision`` and run one preset from that checkout, with its own source on the path."""
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", run.revision], check=True)
    environment = {key: value for key, value in os.environ.items() if key not in _FOREIGN_ENVIRONMENT}
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo / "src"), environment.get("PYTHONPATH", "")]))
    command = [
        sys.executable,
        benchmark_script(repo),
        f"--preset={preset}",
        f"--backends={BACKEND}",
        f"--validation-modes={VALIDATION}",
        "--dtypes=float32",
        f"--process-rounds={rounds}",
        "--expect-implementation=triton",
        f"--label={RUN_LABEL}",
        f"--output={output}",
    ]
    subprocess.run(command, cwd=repo, env=environment, check=True)


def measure(repo: Path, runs: list[Run], preset: str, rounds: int, directory: Path) -> list[tuple[Run, list[dict]]]:
    """Run every pass of one preset and return each pass's validated records."""
    passes = []
    for index, run in enumerate(runs):
        output = directory / f"ab-{preset}-{index}-{run.revision[:12]}.jsonl"
        run_preset(repo, run, preset, rounds, output)
        passes.append((run, validated_records(output, run.revision, repo, rounds)))
    return passes


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", required=True, help="full commit of the revision to compare against")
    parser.add_argument("--candidate", required=True, help="full commit of the revision under test")
    parser.add_argument(
        "--extra-candidates",
        default="",
        help="comma-separated full commits measured in the same session, after the candidate",
    )
    parser.add_argument("--presets", default=",".join(PRESETS), help="comma-separated; the first is gated for a gain")
    parser.add_argument("--process-rounds", type=int, default=3)
    parser.add_argument("--gain-threshold", type=float, default=0.90, help="largest median ratio that counts as a gain")
    parser.add_argument("--guard", type=float, default=1.03, help="largest ratio any other preset may show")
    parser.add_argument("--repo-url", default=REPO_URL)
    parser.add_argument("--output-dir", type=Path, default=Path("test-outputs"))
    arguments = parser.parse_args(argv)
    if len(arguments.reference) != 40 or len(arguments.candidate) != 40:
        parser.error("--reference and --candidate must be full 40-character commits")
    arguments.extra_candidates = tuple(filter(None, arguments.extra_candidates.split(",")))
    if any(len(revision) != 40 for revision in arguments.extra_candidates):
        parser.error("--extra-candidates must be full 40-character commits")
    return arguments


def main(argv: list[str] | None = None) -> int:
    """Run the comparison, write the records and the summary, and return a non-zero code on bad evidence."""
    arguments = parse_arguments(argv)
    runs = build_runs(arguments.reference, arguments.candidate, arguments.extra_candidates)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    sections, combined = [], []
    with tempfile.TemporaryDirectory(prefix="torch-hungarian-ab-") as scratch:
        repo = Path(scratch) / "repo"
        subprocess.run(["git", "clone", "-q", arguments.repo_url, str(repo)], check=True)
        for preset in arguments.presets.split(","):
            passes = measure(repo, runs, preset, arguments.process_rounds, Path(scratch))
            medians = [warm_medians(records) for _, records in passes]
            for index in range(1, len(runs) - 1):
                comparison = compare(preset, medians[0], medians[index], medians[-1], runs[index].label)
                sections.append(format_comparison(comparison, arguments.gain_threshold, arguments.guard))
            combined += [{**record, "ab_run": run.label} for run, records in passes for record in records]
    summary = "\n\n".join(sections)
    print(summary)
    (arguments.output_dir / "benchmark-ab.txt").write_text(summary + "\n")
    (arguments.output_dir / "benchmark-ab.jsonl").write_text("".join(json.dumps(record) + "\n" for record in combined))
    return 0


if __name__ == "__main__":
    sys.exit(main())
