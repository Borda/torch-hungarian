"""Check that the README's Triton Colab cell expects the current package version.

Purpose: Catch version drift when the README or package initializer changes.
Scope: Read the version assignment as source text so the check can run without
    importing the package or installing its runtime dependencies. The legacy
    CUDA cell intentionally targets an older release.
Usage: Run ``python .github/scripts/check_readme_version_pin.py`` or pass
    ``--readme`` and ``--init`` to check alternate inputs.
Outputs: Report discrepancies to standard error without modifying either file.
Failure: Exit with status 1 when the Triton pin or version assignment is missing
    or the two values differ.
Used by: The local pre-commit hook and its unit tests.
"""

import argparse
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VERSION_ASSIGNMENT = re.compile(r'^__version__[ \t]*=[ \t]*"([^"\r\n]+)"[ \t]*(?:#.*)?$', re.MULTILINE)
# The Colab command wraps its arguments in quotes, which can border an option or its value.
_TRITON_OPTION = re.compile(r"""(?<![^\s"'`])--expect-implementation[ \t]+triton(?=$|[\s"'`])""")
_VERSION_OPTION = re.compile(r"""(?<![^\s"'`])--expect-package-version[ \t]+([^\s"'`]+)""")


def main(argv: list[str] | None = None) -> int:
    """Verify the README's Triton pin against the package version assignment.

    Args:
        argv: Command-line arguments, or None to read them from the process.

    Returns:
        Zero for a matching pin or one for a missing or mismatched value.

    Examples:
        Check the README and initializer in this checkout::

            python .github/scripts/check_readme_version_pin.py
    """
    parser = argparse.ArgumentParser(description="Check the README's Triton Colab version pin.")
    parser.add_argument("--readme", type=Path, default=_REPO_ROOT / "README.md", help="README to check")
    parser.add_argument(
        "--init",
        type=Path,
        default=_REPO_ROOT / "src" / "torch_linear_assignment" / "__init__.py",
        help="Package initializer declaring __version__",
    )
    args = parser.parse_args(argv)

    version = _VERSION_ASSIGNMENT.search(args.init.read_text(encoding="utf-8"))
    if version is None:
        print(f'{args.init}: missing __version__ = "..." assignment', file=sys.stderr)
        return 1
    expected = version[1]

    for line_number, line in enumerate(args.readme.read_text(encoding="utf-8").splitlines(), start=1):
        if not _TRITON_OPTION.search(line):
            continue
        pin = _VERSION_OPTION.search(line)
        if pin is None:
            continue
        found = pin[1]
        if found == expected:
            return 0
        print(f"{args.readme}:{line_number}: Triton Colab pin found {found}, expected {expected}", file=sys.stderr)
        return 1

    print(f"{args.readme}: missing --expect-package-version on a --expect-implementation triton line", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
