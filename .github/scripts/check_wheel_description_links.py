"""Check that the built wheel's long description holds only absolute links.

Purpose: PyPI renders the description with no repository around it, so a relative link is broken.
Scope: Read the ``METADATA`` of the first wheel in ``--dist``. Relative links are found with the
    parser of ``readme_absolute_urls.py``, so text inside code and HTML comments does not count.
Usage: Run ``python .github/scripts/check_wheel_description_links.py --repo owner/name --ref <sha>``
    from the repository root, after the rewriter and the build.
Outputs: Report what is wrong to standard error without modifying any file.
Failure: Exit with status 1 when no wheel is built, no link carries the rewritten image prefix, or a
    relative link is left.
Used by: The ``pkg-build`` CI job and its unit tests.
"""

import argparse
import sys
import zipfile
from email import message_from_string
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_absolute_urls import absolutize  # noqa: E402  # the sibling script is importable only after the insert


def main(argv: list[str] | None = None) -> int:
    """Verify the links in the long description of the built wheel.

    Args:
        argv: Command-line arguments, or None to read them from the process.

    Returns:
        Zero when every link is absolute, or one otherwise.

    Examples:
        Check the wheel built in ``dist/``::

            python .github/scripts/check_wheel_description_links.py --repo owner/name --ref abc123
    """
    parser = argparse.ArgumentParser(description="Check the links in the wheel's long description.")
    parser.add_argument("--repo", required=True, help="Repository as owner/name")
    parser.add_argument("--ref", required=True, help="Commit the links are pinned to")
    parser.add_argument("--dist", type=Path, default=Path("dist"), help="Directory holding the wheel")
    parser.add_argument("--root", type=Path, default=Path(), help="Repository root the links resolve against")
    args = parser.parse_args(argv)

    wheels = sorted(args.dist.glob("*.whl"))
    if not wheels:
        print(f"no wheel in {args.dist}", file=sys.stderr)
        return 1
    with zipfile.ZipFile(wheels[0]) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        description = message_from_string(archive.read(name).decode("utf-8")).get_payload()

    prefix = f"https://raw.githubusercontent.com/{args.repo}/{args.ref}/"
    if prefix not in description:
        print(f"no rewritten image link with prefix {prefix} in {wheels[0]}", file=sys.stderr)
        return 1
    # A second rewrite finds the destinations the parser still sees as relative.
    _, left = absolutize(description, args.repo, args.ref, args.root.resolve())
    if left:
        print(f"relative links survived in {wheels[0]}: {[target for target, _ in left]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
