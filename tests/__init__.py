"""Shared SciPy oracle and deterministic cost cases for the test suites."""

import pytest
import torch
from scipy.optimize import linear_sum_assignment


def _host_solver_cost(cost: torch.Tensor) -> torch.Tensor:
    """Return the cost on the host in the solver dtype: float64 stays, every other dtype becomes float32."""
    return cost.detach().to(device="cpu", dtype=torch.float64 if cost.dtype == torch.float64 else torch.float32)


def scipy_assignment(cost: torch.Tensor) -> torch.Tensor:
    """Return SciPy's ``(B, W)`` assignment, with ``-1`` for an unmatched worker."""
    host_cost = _host_solver_cost(cost)
    expected = torch.full(host_cost.shape[:2], -1, dtype=torch.long)
    for batch_index, matrix in enumerate(host_cost):
        row_ind, col_ind = linear_sum_assignment(matrix.numpy())
        expected[batch_index, torch.from_numpy(row_ind)] = torch.from_numpy(col_ind)
    return expected


def scipy_indices(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SciPy's row-sorted ``(row_ind, col_ind)`` stacked over the batch."""
    pairs = [linear_sum_assignment(matrix.numpy()) for matrix in _host_solver_cost(cost)]
    rows = torch.stack([torch.from_numpy(row_ind) for row_ind, _ in pairs]).long()
    cols = torch.stack([torch.from_numpy(col_ind) for _, col_ind in pairs]).long()
    return rows, cols


#: Small costs for both solver paths: batching, both orientations, ties, signs, dtypes, forbidden edges and layout.
DETERMINISTIC_COSTS = [
    pytest.param(
        torch.tensor(
            [
                [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]],
                [[8.0, 7.0, 2.0], [6.0, 4.0, 3.0], [5.0, 9.0, 1.0]],
            ]
        ),
        id="square-batch-isolated",
    ),
    pytest.param(torch.tensor([[[9.0, 2.0, 7.0, 8.0], [6.0, 4.0, 3.0, 7.0]]]), id="wide-workers-unassigned"),
    pytest.param(torch.tensor([[[8.0, 4.0], [5.0, 2.0], [9.0, 6.0], [9.0, 4.0]]]), id="tall-transpose-path"),
    pytest.param(torch.zeros((1, 3, 3)), id="exact-ties"),
    pytest.param(torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]]), id="evolving-scan-order-ties"),
    pytest.param(torch.tensor([[[-4.0, -1.0, -3.0], [-2.0, -5.0, -6.0], [-7.0, -8.0, -9.0]]]), id="negative-costs"),
    pytest.param(torch.tensor([[[9, 1, 8], [2, 7, 3], [6, 4, 5]]], dtype=torch.int64), id="integer-costs"),
    pytest.param(torch.tensor([[[float("inf"), 1.0], [2.0, float("inf")]]]), id="positive-infinity-forbidden-edges"),
    pytest.param(
        torch.tensor([[[9.0, 5.0, 1.0], [4.0, 8.0, 3.0], [7.0, 2.0, 6.0], [0.0, 10.0, 11.0]]]).transpose(1, 2),
        id="non-contiguous",
    ),
    # SciPy assigns [1, 0] here, but [0, 1] once float32 rounds 1 + 1e-8 to 1, so a narrowed solve fails this case.
    pytest.param(
        torch.tensor([[[1.0 + 1e-8, 1.0], [1.0, 1.0 + 1e-8]]], dtype=torch.float64),
        id="float64-below-float32-resolution",
    ),
]
