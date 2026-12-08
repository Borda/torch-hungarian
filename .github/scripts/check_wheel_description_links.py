"""Check that the wheel description contains a rewritten README image link."""

import os
import zipfile
from email import message_from_string
from pathlib import Path

repo, ref = os.environ["REPO"], os.environ["REF"]
wheel = next(Path("dist").glob("*.whl"))
with zipfile.ZipFile(wheel) as archive:
    name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
    description = message_from_string(archive.read(name).decode("utf-8")).get_payload()

assert f"https://raw.githubusercontent.com/{repo}/{ref}/" in description, f"no rewritten image link in {wheel}"
