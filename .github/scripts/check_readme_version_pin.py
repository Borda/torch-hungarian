import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
readme = root / "README.md"
init = root / "src" / "torch_linear_assignment" / "__init__.py"
version = re.search(
    r'^__version__[ \t]*=[ \t]*"([^"\r\n]+)"[ \t]*(?:#.*)?$', init.read_text(encoding="utf-8"), re.MULTILINE
)
if version is None:
    sys.exit(f'{init}: missing __version__ = "..." assignment')

for line_number, line in enumerate(readme.read_text(encoding="utf-8").splitlines(), start=1):
    if not re.search(r"""(?<![^\s"'`])--expect-implementation[ \t]+triton(?=$|[\s"'`])""", line):
        continue
    pin = re.search(r"""(?<![^\s"'`])--expect-package-version[ \t]+([^\s"'`]+)""", line)
    if pin is None:
        continue
    if pin[1] != version[1]:
        sys.exit(f"{readme}:{line_number}: Triton Colab pin found {pin[1]}, expected {version[1]}")
    break
else:
    sys.exit(f"{readme}: missing --expect-package-version on a --expect-implementation triton line")
