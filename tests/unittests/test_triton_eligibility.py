"""Host-independent checks for the shared compiled-kernel test helpers."""

from types import SimpleNamespace

import pytest
import torch

from tests import _triton_eligibility
from tests._triton_eligibility import compiled_triton_skip_reason, record_solves


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        pytest.param(
            "darwin",
            "compiled Triton acceptance requires Linux; macOS fallback is not kernel evidence",
            id="macos",
        ),
        pytest.param(
            "win32",
            "compiled Triton acceptance requires Linux; Windows fallback is not kernel evidence",
            id="windows",
        ),
        pytest.param(
            "freebsd14",
            "compiled Triton acceptance requires Linux; freebsd14 fallback is not kernel evidence",
            id="other-platform",
        ),
    ],
)
def test_skip_reason_names_the_actual_non_linux_platform(monkeypatch, platform, expected):
    """Name the host the suite runs on, instead of calling every non-Linux platform macOS."""
    monkeypatch.setattr(_triton_eligibility, "sys", SimpleNamespace(platform=platform))

    assert compiled_triton_skip_reason() == expected


def test_skip_reason_on_linux_moves_past_the_platform_check(monkeypatch):
    """Judge a Linux host on its CUDA and Triton setup, never on its platform."""
    monkeypatch.setattr(_triton_eligibility, "sys", SimpleNamespace(platform="linux"))

    reason = compiled_triton_skip_reason()

    assert reason is None or "requires Linux" not in reason


def test_record_solves_logs_each_cost_shape_and_returns_the_solver_result(monkeypatch):
    """Forward every argument to the wrapped solver and log the cost shape of each call."""
    seen = []

    def solve(cost, validation, **kwargs):
        seen.append((validation, kwargs))
        return "solved"

    owner = SimpleNamespace(_solve=solve)
    log = record_solves(monkeypatch, owner, "_solve")

    assert owner._solve(torch.zeros(2, 3, 4), "off", pairs=None) == "solved"
    assert owner._solve(torch.zeros(5, 1, 7), "full") == "solved"
    assert log == [(2, 3, 4), (5, 1, 7)]
    assert seen == [("off", {"pairs": None}), ("full", {})]


def test_record_solves_counts_a_solve_that_raises(monkeypatch):
    """Log the call before the solver runs, so a launch that reports an error is still counted."""

    def solve(cost):
        raise ValueError("cost matrix is infeasible")

    owner = SimpleNamespace(_solve=solve)
    log = record_solves(monkeypatch, owner, "_solve")

    with pytest.raises(ValueError, match="infeasible"):
        owner._solve(torch.zeros(5, 3, 3))
    assert log == [(5, 3, 3)]
