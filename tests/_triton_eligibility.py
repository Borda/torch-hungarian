"""Host eligibility for tests that must run the compiled Triton kernel, shared by both suites.

On an unsupported platform the public API falls back to SciPy. That is useful behavior but not
evidence that a Triton kernel compiled or executed, so kernel tests skip with the exact reason.
The public API also sends small batches to SciPy on purpose, so tests that go through it log
which solver ran with ``record_solves``.
"""

import importlib
import re
import sys
from collections.abc import Callable
from typing import Any

import pytest
import torch

MINIMUM_TORCH_VERSION = (2, 4)

#: Readable names for the ``sys.platform`` values of the non-Linux hosts the package supports.
_PLATFORM_NAMES = {"darwin": "macOS", "win32": "Windows"}


def compiled_triton_skip_reason() -> str | None:
    """Return why compiled-kernel tests cannot honestly run on this host."""
    if sys.platform != "linux":
        platform_name = _PLATFORM_NAMES.get(sys.platform, sys.platform)
        return f"compiled Triton acceptance requires Linux; {platform_name} fallback is not kernel evidence"
    if not torch.cuda.is_available():
        return "compiled Triton acceptance requires an available CUDA device"
    if torch.version.cuda is None:
        return "compiled Triton acceptance requires a CUDA-enabled PyTorch build"
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if version is None or tuple(map(int, version.groups())) < MINIMUM_TORCH_VERSION:
        return "compiled Triton acceptance requires PyTorch 2.4 or newer"
    try:
        importlib.import_module("triton")
    except ModuleNotFoundError as error:
        if error.name == "triton":
            return "compiled Triton acceptance requires the optional triton package"
        raise
    return None


def compiled_device_params() -> "list[pytest.ParameterSet]":
    """Parametrize every supported CUDA device or report the exact ineligibility."""
    reason = compiled_triton_skip_reason()
    if reason is not None:
        return [pytest.param(None, marks=pytest.mark.skip(reason=reason), id="ineligible")]

    params: list[pytest.ParameterSet] = []
    for device_index in range(torch.cuda.device_count()):
        capability = torch.cuda.get_device_capability(device_index)
        device = torch.device(f"cuda:{device_index}")
        if capability < (8, 0):
            params.append(
                pytest.param(
                    device,
                    marks=pytest.mark.skip(
                        reason=(
                            "compiled Triton acceptance requires NVIDIA compute "
                            f"capability >= 8.0; cuda:{device_index} is {capability}"
                        )
                    ),
                    id=f"cuda-{device_index}-sm-{capability[0]}{capability[1]}",
                )
            )
            continue
        params.append(
            pytest.param(
                device,
                id=f"cuda-{device_index}-sm-{capability[0]}{capability[1]}",
            )
        )
    return params


def record_solves(monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> list[tuple[int, ...]]:
    """Wrap the solver ``owner.name`` so each call logs its cost shape; return the log.

    The shape is logged before the call, so a solve that raises is still counted. Wrap the
    Triton backend's ``_solve`` to count kernel launches, or the public module's
    ``_solve_on_host`` to count SciPy solves.
    """
    calls: list[tuple[int, ...]] = []
    original: Callable[..., Any] = getattr(owner, name)

    def recorded(cost: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        calls.append(tuple(cost.shape))
        return original(cost, *args, **kwargs)

    monkeypatch.setattr(owner, name, recorded)
    return calls
