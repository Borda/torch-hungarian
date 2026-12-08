"""Install each built distribution and check it against the release tag.

Purpose: Stop a release whose wheel or source distribution carries another version than its tag.
Scope: Reinstall every ``*.whl`` and ``*.tar.gz`` in ``<workspace>/dist`` into the running
    interpreter, without dependencies, then read the installed version and import location.
Usage: Run ``python .github/scripts/verify_distributions.py --workspace <checkout> --tag <tag>``
    from outside the checkout, so the import cannot be served by the working tree.
Outputs: Print the version and module path of each distribution. The interpreter keeps the last
    installed one.
Failure: Exit with status 1 when a kind of distribution is missing, a version differs from the tag,
    or the package resolves to the checkout. A failed install raises.
Used by: The release build job of the publish workflow and its unit tests.
"""

import argparse
import importlib.metadata as metadata
import importlib.util
import subprocess
import sys
from pathlib import Path


def _check(path: Path, expected: str, workspace: Path) -> None:
    """Reinstall one distribution and compare what got installed with the release."""
    pip = [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(path)]
    subprocess.run(pip, check=True)
    # The install happened after this interpreter started, so drop its cached directory listings.
    importlib.invalidate_caches()
    actual = metadata.version("torch-hungarian")
    if actual != expected:
        raise ValueError(f"release tag {expected!r} != {path.name} version {actual!r}")
    origin = Path(importlib.util.find_spec("torch_linear_assignment").origin).resolve()
    if workspace in origin.parents:
        raise ValueError(f"{path.name} import shadowed by the checkout: {origin}")
    print(f"{path.name}: version {actual} | module {origin}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Verify the wheel and the source distribution against the release tag.

    Args:
        argv: Command-line arguments, or None to read them from the process.

    Returns:
        Zero when both kinds of distribution match the tag, or one otherwise.

    Examples:
        Check the distributions of a ``0.3.0`` release from a directory outside the checkout::

            python /path/to/checkout/.github/scripts/verify_distributions.py \\
                --workspace /path/to/checkout --tag 0.3.0
    """
    parser = argparse.ArgumentParser(description="Check built distributions against the release tag.")
    parser.add_argument("--workspace", type=Path, required=True, help="Checkout holding the dist directory")
    parser.add_argument("--tag", required=True, help="Release tag, with or without a leading v")
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    dist = workspace / "dist"
    expected = args.tag.removeprefix("v")
    for pattern in ("*.whl", "*.tar.gz"):
        found = sorted(dist.glob(pattern))
        if not found:
            print(f"no {pattern} distribution in {dist}", file=sys.stderr)
            return 1
        for path in found:
            try:
                _check(path, expected, workspace)
            except ValueError as error:
                print(error, file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
