"""Check the installed distribution, named in the first argument, against the release tag."""

import importlib.util
import os
import sys
from importlib import metadata
from pathlib import Path

distribution = Path(sys.argv[1]).name
expected = os.environ["GITHUB_REF_NAME"].removeprefix("v")
actual = metadata.version("torch-hungarian")
assert actual == expected, f"release tag {expected!r} != {distribution} version {actual!r}"
origin = Path(importlib.util.find_spec("torch_linear_assignment").origin).resolve()
workspace = Path(os.environ["GITHUB_WORKSPACE"]).resolve()
assert workspace not in origin.parents, f"{distribution} import shadowed by the checkout: {origin}"
print(f"{distribution}: version {actual} | module {origin}")
