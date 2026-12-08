"""Fail when the built wheel's long description holds a relative link, which PyPI cannot resolve."""

import os
import zipfile
from email import message_from_string
from pathlib import Path

from readme_absolute_urls import absolutize

repo, ref = os.environ["REPO"], os.environ["REF"]
wheel = next(Path("dist").glob("*.whl"))
with zipfile.ZipFile(wheel) as archive:
    name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
    description = message_from_string(archive.read(name).decode("utf-8")).get_payload()

assert f"https://raw.githubusercontent.com/{repo}/{ref}/" in description, f"no rewritten image link in {wheel}"
# A second rewrite finds the destinations the parser still sees as relative.
_, left = absolutize(description, repo, ref, Path.cwd())
assert not left, f"relative links survived in {wheel}: {[target for target, _ in left]}"
