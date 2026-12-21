import importlib
import subprocess
import sys
import textwrap
import warnings
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import torch_linear_assignment.assignment as assignment_module
from tests import DETERMINISTIC_COSTS, scipy_assignment, scipy_indices
from tests._triton_eligibility import compiled_device_params, record_solves
from torch_linear_assignment import (
    assignment_to_indices,
    batch_linear_assignment,
    batch_linear_assignment_indices,
    uses_triton,
)


def _tensors(result: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Return a public call's output as a tuple: the assignment alone, or the index pair."""
    return result if isinstance(result, tuple) else (result,)


@pytest.mark.parametrize("cost", DETERMINISTIC_COSTS)
def test_batch_linear_assignment_cpu_matches_scipy_deterministic_costs(cost):
    """Prevent CPU regressions in batching, rectangular handling, tie selection, dtype and layout."""
    expected = scipy_assignment(cost)

    actual = batch_linear_assignment(cost)

    assert actual.dtype == torch.long
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "solve",
    [
        pytest.param(batch_linear_assignment, id="assignment"),
        pytest.param(batch_linear_assignment_indices, id="indices"),
        pytest.param(partial(batch_linear_assignment_indices, validate="off"), id="indices-validate-off"),
    ],
)
@pytest.mark.parametrize(
    ("cost", "error", "message"),
    [
        pytest.param(torch.zeros(3, 3), ValueError, "Need 3-dimensional tensor", id="rank"),
        pytest.param(torch.tensor([[[4 + 1j, 1 + 2j], [2 + 3j, 3 + 4j]]]), TypeError, "Complex costs", id="complex64"),
        pytest.param(
            torch.tensor([[[complex(1, float("nan"))]]], dtype=torch.complex128),
            TypeError,
            "Complex costs",
            id="imaginary-nan",
        ),
        pytest.param(torch.empty((0, 2, 2), dtype=torch.complex64), TypeError, "Complex costs", id="complex-empty"),
        pytest.param(torch.tensor([[[0.0, float("nan")]]]), ValueError, "invalid numeric entries", id="nan"),
        pytest.param(
            torch.tensor([[[0.0, float("-inf")]]]), ValueError, "invalid numeric entries", id="negative-infinity"
        ),
        pytest.param(torch.full((1, 2, 2), float("inf")), ValueError, "infeasible", id="infeasible"),
    ],
)
def test_public_calls_reject_invalid_costs(solve, cost, error, message):
    """Raise the documented error for a wrong rank, a complex dtype, NaN, -inf or an infeasible cost."""
    with pytest.raises(error, match=message):
        solve(cost)


def test_package_import_does_not_require_optional_backend_modules():
    """Prevent project-private accelerator modules from becoming eager imports."""
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockOptionalBackend(importlib.abc.MetaPathFinder):
            blocked = {"torch_linear_assignment._triton"}

            def find_spec(self, fullname, path=None, target=None):
                if fullname in self.blocked:
                    raise ModuleNotFoundError(f"blocked optional dependency: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, BlockOptionalBackend())
        import torch
        from torch_linear_assignment import batch_linear_assignment

        cost = torch.tensor([[[4.0, 1.0], [2.0, 3.0]]])
        expected = torch.tensor([[1, 0]], dtype=torch.long)
        assert torch.equal(batch_linear_assignment(cost), expected)
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("solve", "oracle"),
    [
        pytest.param(batch_linear_assignment, scipy_assignment, id="assignment"),
        pytest.param(batch_linear_assignment_indices, scipy_indices, id="indices"),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float32, id="fp32"),
        pytest.param(torch.float64, id="fp64"),
        pytest.param(torch.bfloat16, id="bf16"),
    ],
)
def test_public_calls_accept_costs_requiring_grad(solve, oracle, dtype):
    """Solve model-derived costs without altering the input's autograd graph."""
    leaf = torch.tensor([[[4.0, 1.0], [2.0, 3.0]]], dtype=dtype, requires_grad=True)
    cost = leaf * 2
    original = cost.detach().clone()

    actual = _tensors(solve(cost))

    for output, expected in zip(actual, _tensors(oracle(cost)), strict=True):
        assert torch.equal(output, expected)
        assert not output.requires_grad
    assert cost.requires_grad
    assert torch.equal(cost.detach(), original)
    cost.sum().backward()
    assert torch.equal(leaf.grad, torch.full_like(leaf, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.int64, id="integer"),
        pytest.param(torch.bfloat16, id="bfloat16"),
        pytest.param(torch.float32, id="float32-requires-grad"),
    ],
)
def test_batch_linear_assignment_cuda_fallback_uses_promoted_scipy_once(monkeypatch, dtype):
    """Keep fallback promotion, autograd inputs, and warn-once behavior consistent."""
    cpu_cost = torch.tensor(
        [[[8.0, 1.0, 5.0], [3.0, 7.0, 2.0], [6.0, 4.0, 9.0]]],
        dtype=dtype,
        requires_grad=dtype == torch.float32,
    )
    cost = cpu_cost.cuda()
    expected = scipy_assignment(cpu_cost.detach().to(torch.float32))
    monkeypatch.setattr(assignment_module, "_CUDA_FALLBACK_WARNING_EMITTED", False)
    monkeypatch.setattr(assignment_module, "_cuda_uses_triton", lambda _: False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = batch_linear_assignment(cost)
        second = batch_linear_assignment(cost)

    assert len(caught) == 1
    assert "Triton linear-assignment support" in str(caught[0].message)
    assert first.device == cost.device
    assert first.dtype == torch.long
    assert torch.equal(first.cpu(), expected)
    assert torch.equal(second.cpu(), expected)
    if dtype == torch.float32:
        assert cost.requires_grad
        cost.sum().backward()
        assert torch.equal(cpu_cost.grad, torch.ones_like(cpu_cost))


@pytest.mark.parametrize("device", compiled_device_params())
@pytest.mark.parametrize(
    ("shape", "seed"),
    [
        pytest.param((16, 20, 40), 32, id="batched-direct"),
        pytest.param((16, 30, 10), 36, id="batched-transpose"),
    ],
)
def test_batch_linear_assignment_cuda_integer_parity_is_reproducible(monkeypatch, device, shape, seed):
    """Pin CUDA integer parity to replayable matrices solved by the Triton kernel."""
    cost = torch.randint(-10, 10, shape, generator=torch.Generator().manual_seed(seed))
    launches = record_solves(monkeypatch, importlib.import_module("torch_linear_assignment._triton"), "_solve")

    actual = batch_linear_assignment(cost.to(device)).cpu()

    assert len(launches) == 1
    assert torch.equal(actual, scipy_assignment(cost)), f"shape={shape}, seed={seed}"


class _DeviceProxy(torch.Tensor):
    """A host tensor that reports another device, so device handling runs without that hardware."""

    reported_device: torch.device

    @property
    def device(self) -> torch.device:
        """Report the device the tensor stands in for."""
        return self.reported_device

    @property
    def is_cuda(self) -> bool:
        """Report whether the stand-in device is a CUDA device."""
        return self.reported_device.type == "cuda"

    def cpu(self, *args, **kwargs) -> torch.Tensor:
        """Return the plain host tensor, as a copy off a real accelerator would."""
        return self.as_subclass(torch.Tensor)


def _device_proxy(cost: torch.Tensor, device: str) -> _DeviceProxy:
    """Wrap a host cost so it reports ``device``."""
    proxy = cost.as_subclass(_DeviceProxy)
    proxy.reported_device = torch.device(device)
    return proxy


@patch.object(assignment_module, "batch_linear_assignment_cpu", wraps=assignment_module.batch_linear_assignment_cpu)
@pytest.mark.parametrize("solve", [batch_linear_assignment, batch_linear_assignment_indices])
def test_public_calls_solve_other_accelerators_on_host(host_solver: MagicMock, solve):
    """Prevent an MPS, XPU or other non-CUDA input from reaching the host solver off its device."""
    host_cost = torch.rand((2, 4, 6), generator=torch.Generator().manual_seed(6))

    outputs = _tensors(solve(_device_proxy(host_cost, "meta")))

    host_solver.assert_called_once()
    assert host_solver.call_args.args[0].device == torch.device("cpu")
    for output in outputs:
        assert output.device.type == "meta"
        assert output.dtype == torch.long
        assert output.shape == (2, 4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 4, 4), id="square"),
        pytest.param((1, 6, 3), id="tall"),
        pytest.param((1, 3, 6), id="wide"),
    ],
)
def test_batch_linear_assignment_solves_mps_costs_on_host(shape):
    """Return SciPy's assignment on the MPS device for square, tall and wide costs."""
    cost = torch.rand(shape, generator=torch.Generator().manual_seed(11))

    result = batch_linear_assignment(cost.to("mps"))

    assert result.device.type == "mps"
    assert torch.equal(result.cpu(), scipy_assignment(cost))


@pytest.mark.parametrize(
    ("current_index", "cost_index", "entered"),
    [
        pytest.param(0, 1, [1], id="other-device"),
        pytest.param(1, 1, [], id="current-device"),
    ],
)
def test_batch_linear_assignment_cuda_launches_on_the_cost_device(monkeypatch, current_index, cost_index, entered):
    """Prevent a cost on a non-current GPU from launching on the current one, without a guard on the common path."""
    state = {"current": current_index}
    entered_indices = []
    launched_on = []

    class FakeDeviceContext:
        """Stand in for ``torch.cuda.device`` by moving a fake current-device index."""

        def __init__(self, device):
            self.index = torch.device(device).index

        def __enter__(self):
            entered_indices.append(self.index)
            self.previous, state["current"] = state["current"], self.index

        def __exit__(self, *exc_info):
            state["current"] = self.previous

    def launch(cost):
        launched_on.append(state["current"])
        return "assignment"

    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "device", FakeDeviceContext)
    monkeypatch.setattr(
        assignment_module, "_load_triton_backend", lambda: SimpleNamespace(batch_linear_assignment=launch)
    )

    cost = _device_proxy(torch.zeros(1, 2, 2), f"cuda:{cost_index}")

    assert assignment_module.batch_linear_assignment_cuda(cost) == "assignment"
    assert launched_on == [cost_index]
    assert entered_indices == entered
    assert state["current"] == current_index


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((3, 4, 4), id="square"),
        pytest.param((2, 6, 3), id="tall"),
        pytest.param((2, 3, 6), id="wide"),
        pytest.param((1, 1, 5), id="one-worker"),
        pytest.param((4, 5, 1), id="one-task"),
        pytest.param((2, 40, 7), id="very-tall"),
        pytest.param((2, 7, 40), id="very-wide"),
    ],
)
def test_batch_linear_assignment_indices_match_scipy_pairs(shape):
    """Return SciPy's row-sorted pairs, of static shape (B, min(W, T)), for every orientation."""
    cost = torch.rand(shape, generator=torch.Generator().manual_seed(shape[1] * 31 + shape[2]))

    rows, cols = batch_linear_assignment_indices(cost)

    expected_rows, expected_cols = scipy_indices(cost)
    assert rows.shape == cols.shape == (shape[0], min(shape[1:]))
    assert rows.dtype == cols.dtype == torch.long
    assert torch.equal(rows, expected_rows)
    assert torch.equal(cols, expected_cols)


@pytest.mark.parametrize("shape", [pytest.param((3, 9, 5), id="tall"), pytest.param((3, 5, 9), id="wide")])
def test_assignment_to_indices_matches_scipy_pairs(shape):
    """Convert an assignment, unassigned workers included, to SciPy's row-sorted pairs."""
    cost = torch.rand(shape, generator=torch.Generator().manual_seed(5))

    rows, cols = assignment_to_indices(batch_linear_assignment(cost))

    expected_rows, expected_cols = scipy_indices(cost)
    assert torch.equal(rows, expected_rows)
    assert torch.equal(cols, expected_cols)


def test_assignment_to_indices_returns_no_pairs_for_an_empty_batch():
    """Return (0, 0) pairs for an assignment with no problems."""
    rows, cols = assignment_to_indices(torch.empty((0, 4), dtype=torch.long))

    assert rows.shape == cols.shape == (0, 0)


def test_assignment_to_indices_rejects_inconsistent_matching_sizes():
    """Raise the documented error when the problems of a batch match different numbers of workers."""
    with pytest.raises(ValueError, match="Inconsistent matching sizes"):
        assignment_to_indices(torch.tensor([[1, 0], [1, -1]]))


_EMPTY_COST_DEVICES = [
    "cpu",
    pytest.param("meta", id="non-cuda-device"),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
]


@patch.object(
    assignment_module,
    "batch_linear_assignment_cpu",
    side_effect=AssertionError("a cost without pairs reached the host solver"),
)
@pytest.mark.parametrize("device", _EMPTY_COST_DEVICES)
@pytest.mark.parametrize(
    ("solve", "shape"),
    [
        pytest.param(batch_linear_assignment, (0, 3, 5), id="assignment-no-batch"),
        pytest.param(batch_linear_assignment, (1, 0, 3), id="assignment-no-workers"),
        pytest.param(batch_linear_assignment, (1, 3, 0), id="assignment-no-tasks"),
        pytest.param(batch_linear_assignment, (1, 0, 0), id="assignment-no-workers-or-tasks"),
        pytest.param(batch_linear_assignment, (4096, 64, 0), id="assignment-large-batch-no-tasks"),
        pytest.param(batch_linear_assignment, (2**40, 0, 7), id="assignment-no-workers-huge-batch"),
        pytest.param(batch_linear_assignment, (0, 2**31, 2**31), id="assignment-no-batch-huge-problems"),
        pytest.param(batch_linear_assignment_indices, (0, 4, 3), id="indices-no-batch"),
        pytest.param(batch_linear_assignment_indices, (2, 0, 3), id="indices-no-workers"),
        pytest.param(batch_linear_assignment_indices, (2, 4, 0), id="indices-no-tasks"),
        pytest.param(batch_linear_assignment_indices, (0, 0, 0), id="indices-all-empty"),
        # A (B, W) int64 assignment this large overflows torch's storage size, so building one fails loudly.
        pytest.param(
            batch_linear_assignment_indices, (2**31, 2**31, 0), id="indices-no-tasks-beyond-addressable-memory"
        ),
        pytest.param(batch_linear_assignment_indices, (1, 2**20, 0), id="indices-single-problem-no-tasks"),
        pytest.param(batch_linear_assignment_indices, (2**40, 0, 7), id="indices-no-workers-huge-batch"),
        pytest.param(batch_linear_assignment_indices, (0, 2**31, 2**31), id="indices-no-batch-huge-problems"),
    ],
)
def test_empty_costs_return_unmatched_results_on_the_input_device_without_a_host_solve(
    _host_solver: MagicMock, device, solve, shape
):
    """Return the all-unassigned (B, W) assignment or empty (B, min(W, T)) pairs without SciPy calls.

    The result stays on the input's device under a different default device.
    """
    cost = torch.empty(shape, device=device)

    with torch.device("meta"):
        outputs = _tensors(solve(cost))

    expected_shape = shape[:2] if solve is batch_linear_assignment else (shape[0], min(shape[1:]))
    for output in outputs:
        assert output.shape == expected_shape
        assert output.dtype == torch.long
        assert output.device == cost.device
        if device != "meta":
            assert bool((output == -1).all())


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(lambda cost: _device_proxy(cost, "meta"), id="non-cuda-device"),
        pytest.param(lambda cost: _device_proxy(cost, "cuda:0"), id="small-batch-on-a-triton-gpu"),
        pytest.param(
            lambda cost: cost.cuda(),
            id="real-cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
        ),
    ],
)
def test_host_routed_indices_report_invalid_costs_with_validate_off(monkeypatch, place):
    """Raise SciPy's error under validate="off" too, since only Triton-routed calls skip error reporting."""

    def triton_unexpected():
        raise AssertionError("a single problem was sent to the Triton backend")

    # An eligible GPU sends a single problem to SciPy, so the Triton backend must never be loaded.
    monkeypatch.setattr(assignment_module, "_cuda_uses_triton", lambda _cost: True)
    monkeypatch.setattr(assignment_module, "_require_triton_backend", triton_unexpected)
    host_solves = record_solves(monkeypatch, assignment_module, "_solve_on_host")
    cost = torch.tensor([[[0.0, float("nan")]]])

    with pytest.raises(ValueError, match="invalid numeric entries"):
        batch_linear_assignment_indices(place(cost), validate="off")

    assert host_solves == [tuple(cost.shape)]


def test_batch_linear_assignment_indices_reject_an_unknown_validate_mode():
    """Name the bad mode instead of treating it as one of the two."""
    with pytest.raises(ValueError, match="Unknown validate mode:"):
        batch_linear_assignment_indices(torch.zeros(1, 2, 2), validate="deferred")


@pytest.mark.parametrize(
    ("batch_size", "side", "host"),
    [
        (1, 4, True),
        (1, 4096, True),
        (2, 64, True),
        (2, 65, False),
        (3, 32, True),
        (3, 33, False),
        (4, 32, True),
        (4, 33, False),
        (5, 8, False),
        (208, 300, False),
        (0, 300, False),
    ],
)
@pytest.mark.parametrize("orientation", ["tall", "wide"])
def test_prefers_host_follows_the_measured_routing_rule(batch_size, side, host, orientation):
    """Route one problem, two up to 64 wide, and up to four up to 32 wide to SciPy, whichever side is larger."""
    workers, tasks = (side, 2) if orientation == "tall" else (2, side)

    assert assignment_module._prefers_host(batch_size, workers, tasks) is host


@pytest.mark.parametrize(
    ("shape", "eligible", "uses_triton", "warns"),
    [
        pytest.param((8, 300, 30), True, True, False, id="large-batch-goes-to-triton"),
        pytest.param((1, 300, 30), True, False, False, id="single-problem-routes-to-host-silently"),
        pytest.param((8, 300, 30), False, False, True, id="ineligible-gpu-warns-and-falls-back"),
        pytest.param((1, 300, 30), False, False, True, id="ineligible-gpu-warns-even-for-one-problem"),
    ],
)
def test_cuda_cost_dispatch_routes_small_batches_to_the_host_without_a_warning(
    monkeypatch, shape, eligible, uses_triton, warns
):
    """Warn about the fallback only when Triton is unavailable, never for a deliberate small-batch route."""
    monkeypatch.setattr(assignment_module, "_CUDA_FALLBACK_WARNING_EMITTED", False)
    monkeypatch.setattr(assignment_module, "_cuda_uses_triton", lambda _: eligible)
    cost = SimpleNamespace(is_cuda=True, shape=shape)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decision = assignment_module._uses_triton(cost)

    assert decision is uses_triton
    assert bool(caught) is warns


@pytest.mark.parametrize(
    ("shape", "device", "eligible", "expected"),
    [
        pytest.param((8, 300, 30), "cuda:0", True, True, id="large-batch"),
        pytest.param((1, 300, 30), "cuda:0", True, False, id="single-problem-goes-to-host"),
        pytest.param((8, 300, 30), "cuda:0", False, False, id="ineligible-gpu"),
        pytest.param((8, 300, 30), "cpu", True, False, id="cpu-device"),
    ],
)
def test_uses_triton_reports_the_route_without_warning(monkeypatch, shape, device, eligible, expected):
    """Tell a caller where a cost would be solved, without spending the once-only fallback warning."""
    monkeypatch.setattr(assignment_module, "_CUDA_FALLBACK_WARNING_EMITTED", False)
    monkeypatch.setattr(assignment_module, "_device_uses_triton", lambda _: eligible)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert uses_triton(shape, torch.device(device)) is expected


@pytest.mark.parametrize("public_call", [batch_linear_assignment, batch_linear_assignment_indices])
def test_cuda_fallback_warning_points_at_the_caller_of_the_public_function(monkeypatch, public_call):
    """Attribute the once-only fallback warning to the user's call, not to the package's dispatch frames."""
    monkeypatch.setattr(assignment_module, "_CUDA_FALLBACK_WARNING_EMITTED", False)
    monkeypatch.setattr(assignment_module, "_cuda_uses_triton", lambda _: False)
    monkeypatch.setattr(assignment_module, "_solve_on_host", lambda _cost: torch.zeros((8, 2), dtype=torch.long))
    monkeypatch.setattr(
        assignment_module, "assignment_to_indices", lambda _assignment: (torch.zeros(8, 2), torch.zeros(8, 2))
    )
    cost = SimpleNamespace(is_cuda=True, ndim=3, shape=(8, 2, 2), device=torch.device("meta"), is_complex=lambda: False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        public_call(cost)

    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_batch_linear_assignment_indices_pass_validate_to_the_triton_backend(monkeypatch):
    """Send the validate mode to the backend and run it with the cost's GPU current."""
    seen = []

    def backend_indices(cost, *, validation):
        seen.append(validation)
        return "pairs"

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(assignment_module, "_uses_triton", lambda _: True)
    monkeypatch.setattr(
        assignment_module,
        "_require_triton_backend",
        lambda: SimpleNamespace(batch_linear_assignment_indices=backend_indices),
    )
    cost = _device_proxy(torch.zeros(8, 2, 2), "cuda:0")

    assert batch_linear_assignment_indices(cost) == "pairs"
    assert batch_linear_assignment_indices(cost, validate="off") == "pairs"
    assert seen == ["full", "off"]
