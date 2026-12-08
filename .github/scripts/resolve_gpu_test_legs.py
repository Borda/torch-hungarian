"""Choose the device counts of the GPU test legs for the checked-out revision."""

import json
import os
import re
import subprocess

requested = os.environ["REQUESTED_DEVICES"]
# The device count belongs in nb_devices: each leg appends its own count to the GPU type, so a
# suffixed request such as L4:2 would ask the one-device leg for two GPUs and build L4:2:2.
gpu = os.environ["REQUESTED_GPU"]
assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", gpu), (
    f"gpu must be a Modal GPU type without a device count, such as L4 or H100; got {gpu!r}. "
    "Select the device counts with nb_devices"
)


def has_tests(pattern: str) -> bool:
    """Report whether the tracked suite of the revision matches; no code of it is imported."""
    grep = subprocess.run(["git", "grep", "-q", "-E", pattern, "HEAD", "--", "tests/"], check=False)
    assert grep.returncode in (0, 1), "could not inspect the workload revision for multi-device tests"
    return grep.returncode == 0


# Current revisions mark their two-device tests; the 0.1.0 revision has the same kind of test
# without the marker, so it is selected by name.
if has_tests(r"^[[:space:]]*@pytest\.mark\.multi_device"):
    multi_selector = "-m multi_device"
elif has_tests(r"^[[:space:]]*def test_[a-z0-9_]*isolates_two_cuda_devices"):
    multi_selector = "-k isolates_two_cuda_devices"
else:
    multi_selector = ""
has_multi_device = bool(multi_selector)

legs = json.loads(requested) if requested else [1, 2] if has_multi_device else [1]
assert isinstance(legs, list) and legs, "nb_devices must be a non-empty JSON list"
assert all(type(n) is int and n > 0 for n in legs), "nb_devices must hold positive integers"
assert len(set(legs)) == len(legs), "nb_devices must hold distinct counts"
assert has_multi_device or max(legs) == 1, (
    "this workload revision has no multi_device marker and no two-device isolation test; use nb_devices=[1]"
)

with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
    print(f"legs={json.dumps(legs)}", file=output)
    print(f"multi_selector={multi_selector}", file=output)
