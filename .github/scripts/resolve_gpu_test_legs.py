"""Choose the device counts of the GPU test legs for the revision under test.

Purpose: Fail before any GPU is requested when the requested type or counts cannot run.
Scope: Search the tracked ``tests/`` of the current checkout with ``git grep``; none of its code is
    imported. The checkout is the revision under test, which can be older than this script.
Usage: Run ``python resolve_gpu_test_legs.py --gpu L4 --devices "" --output "$GITHUB_OUTPUT"`` from
    the root of that checkout.
Outputs: Append the ``legs`` and ``multi_selector`` step outputs to the ``--output`` file.
Failure: Exit with status 1 and a reason when the GPU type or the device counts are not valid.
Used by: The resolver job of the reusable Modal GPU test workflow and its unit tests.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# Current revisions mark their two-device tests; the 0.1.0 revision has the same kind of test
# without the marker, so it is selected by name.
_SELECTORS = (
    (r"^[[:space:]]*@pytest\.mark\.multi_device", "-m multi_device"),
    (r"^[[:space:]]*def test_[a-z0-9_]*isolates_two_cuda_devices", "-k isolates_two_cuda_devices"),
)


def _has_tests(pattern: str) -> bool:
    """Report whether the tracked suite of the revision matches the pattern."""
    grep = subprocess.run(["git", "grep", "-q", "-E", pattern, "HEAD", "--", "tests/"], check=False)
    if grep.returncode not in (0, 1):
        raise ValueError("could not inspect the workload revision for multi-device tests")
    return grep.returncode == 0


def _resolve_legs(requested: str, has_multi_device: bool) -> list[int]:
    """Return the device counts to run, taking the default for the revision when none is requested."""
    legs = json.loads(requested) if requested else [1, 2] if has_multi_device else [1]
    if not isinstance(legs, list) or not legs:
        raise ValueError("nb_devices must be a non-empty JSON list")
    if not all(type(count) is int and count > 0 for count in legs):
        raise ValueError("nb_devices must hold positive integers")
    if len(set(legs)) != len(legs):
        raise ValueError("nb_devices must hold distinct counts")
    if not has_multi_device and max(legs) > 1:
        raise ValueError(
            "this workload revision has no multi_device marker and no two-device isolation test; use nb_devices=[1]"
        )
    return legs


def main(argv: list[str] | None = None) -> int:
    """Check the GPU request and write the leg outputs for the test matrix.

    Args:
        argv: Command-line arguments, or None to read them from the process.

    Returns:
        Zero when the outputs were written, or one for a request that cannot run.

    Examples:
        Resolve the default legs for the checked-out revision::

            python resolve_gpu_test_legs.py --gpu L4 --devices "" --output outputs.txt
    """
    parser = argparse.ArgumentParser(description="Choose the device counts of the GPU test legs.")
    parser.add_argument("--gpu", required=True, help="Modal GPU type without a device count")
    parser.add_argument("--devices", required=True, help="JSON list of device counts; empty selects the default")
    parser.add_argument("--output", type=Path, required=True, help="Step output file to append to")
    args = parser.parse_args(argv)

    # The device count belongs in nb_devices: each leg appends its own count to the GPU type, so a
    # suffixed request such as L4:2 would ask the one-device leg for two GPUs and build L4:2:2.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.gpu):
        print(
            f"gpu must be a Modal GPU type without a device count, such as L4 or H100; got {args.gpu!r}. "
            "Select the device counts with nb_devices",
            file=sys.stderr,
        )
        return 1
    try:
        multi_selector = next((selector for pattern, selector in _SELECTORS if _has_tests(pattern)), "")
        legs = _resolve_legs(args.devices, bool(multi_selector))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    with args.output.open("a", encoding="utf-8") as output:
        print(f"legs={json.dumps(legs)}", file=output)
        print(f"multi_selector={multi_selector}", file=output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
