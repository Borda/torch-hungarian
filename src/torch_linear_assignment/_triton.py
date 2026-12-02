"""Triton implementation of batched rectangular linear assignment.

Purpose:
    Provide the private CUDA implementation selected by ``assignment.py`` on
    supported Linux NVIDIA systems. The module owns no public dispatch policy;
    importing it is deliberately deferred until the caller has established that
    CUDA, the Torch version, and the GPU capability are eligible.

Scope:
    One Triton program solves one batch item. The program is intentionally
    correctness-first: outer augmenting-path steps remain sequential while each
    current set of candidate columns is processed as a masked lane vector.
    Per-search state remains program-local. The row and column counts are compile-time
    constants. Kernel variants also depend on target, dtype, pointer alignment, warp count,
    and output mode, including orientation for pair output. Batch size is not a compile key.
    Each program uses row offsets only when every finite subtraction is safe. Barriers order
    cross-lane workspace reads and writes for both one-warp and multi-warp launches. The
    traversal order reproduces the legacy CUDA and SciPy rectangular-LSAP algorithm.

Usage:
    ``batch_linear_assignment(cuda_cost)`` accepts a three-dimensional CUDA
    cost tensor and returns the stable public ``(B, W)`` long assignment shape.
    The optional validation setting is private benchmark instrumentation; normal
    dispatch always uses the default full validation.

Outputs:
    The kernel writes assignment and temporary Torch workspaces on the input
    device. The wrapper returns worker-to-task indices, using ``-1`` for an
    unmatched worker, and raises ordinary ``ValueError`` exceptions for invalid
    numeric values or infeasible matrices.

Failure:
    The kernel's row pre-pass sets bit 1 of one batch-wide flag when it sees NaN or negative
    infinity, and a failed GPU program sets bit 0. The checked wrapper reads the flag once
    after the launch and raises for an invalid entry first, then for an infeasible problem.
    Triton import, compilation, and GPU execution failures are not swallowed because they do
    not mean the optional dependency is merely absent.

Used by:
    ``torch_linear_assignment.assignment.batch_linear_assignment_cuda``. The
    module is private so its benchmark validation switch and workspace layout do
    not become part of the package API.
"""

from typing import Literal

import torch
import triton
import triton.language as tl

ValidationMode = Literal["full", "off", "nonfinite_only", "infeasibility_flag_only"]
_VALIDATION_MODES: frozenset[str] = frozenset({"full", "off", "nonfinite_only", "infeasibility_flag_only"})


@triton.jit
def _prepass_row(cost, rowmin, row, lane, column_mask, NUM_COLUMNS: tl.constexpr):
    """Store one row's finite minimum and return whether subtracting it keeps every cost exact."""
    row_costs = tl.load(cost + row * NUM_COLUMNS + lane, mask=column_mask, other=float("inf"))
    row_minimum = tl.min(row_costs, axis=0)
    # Padding and forbidden edges must not participate in the finite maximum.
    row_maximum = tl.max(tl.where(row_costs < float("inf"), row_costs, -float("inf")), axis=0)
    all_forbidden = row_minimum == float("inf")
    exact_shift = (row_minimum > 0.0) & (row_maximum <= 2.0 * row_minimum)
    tl.store(rowmin + row, tl.where(all_forbidden, 0.0, row_minimum))
    # The same pass finds NaN and negative infinity, so the host needs no separate reduction.
    # `x != x` is the NaN test: Triton's `tl.min` can ignore NaN, so the minimum alone would miss it.
    nan_count = tl.sum((row_costs != row_costs).to(tl.int32), axis=0)  # noqa: PLR0124
    invalid = (nan_count > 0) | (row_minimum == -float("inf"))
    return all_forbidden | (row_minimum == 0.0) | exact_shift, invalid


# Compile-time row and column counts let the compiler fold loop bounds, masks, and strides.
@triton.jit
def _linear_assignment_kernel(
    cost,
    u,
    v,
    col4row,
    row4col,
    infeasible,
    rowmin,
    pair_rows,
    pair_columns,
    NUM_ROWS: tl.constexpr,
    NUM_COLUMNS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP64: tl.constexpr,
    WRITE_PAIRS: tl.constexpr,
    TALL: tl.constexpr,
):
    """Solve one rectangular assignment problem in a single Triton program.

    The program initializes its own potentials and assignments, so the host never fills them.
    With ``WRITE_PAIRS`` it writes row-sorted int64 indices into two independent
    buffers of shape ``(batch, NUM_ROWS)``. ``TALL`` marks a solve whose rows are
    the caller's tasks, so the output lists matched workers in their original
    order alongside their tasks.
    """
    # int64, so the per-batch offsets below stay exact once a batch holds more than 2**31 elements.
    batch_index = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_N)
    column_mask = lane < NUM_COLUMNS
    row_mask = lane < NUM_ROWS

    cost = cost + batch_index * NUM_ROWS * NUM_COLUMNS
    u = u + batch_index * NUM_ROWS
    v = v + batch_index * NUM_COLUMNS
    col4row = col4row + batch_index * NUM_ROWS
    row4col = row4col + batch_index * NUM_COLUMNS
    rowmin = rowmin + batch_index * NUM_ROWS

    # These addresses depend only on the batch and lane, so they can be formed before any stores.
    cost_columns = cost + lane
    u_lanes = u + lane
    v_lanes = v + lane
    row4col_lanes = row4col + lane

    # Initialize this program's workspaces. The barrier after the pre-pass below orders these
    # stores before the first search reads them. The host zeroes the shared infeasibility flag.
    tl.store(u_lanes, 0.0, mask=row_mask)
    tl.store(v_lanes, 0.0, mask=column_mask)
    tl.store(col4row + lane, -1, mask=row_mask)
    tl.store(row4col_lanes, -1, mask=column_mask)
    if WRITE_PAIRS:
        # Pairs a failed solve leaves unwritten still index in range.
        pair_rows = pair_rows + batch_index * NUM_ROWS
        pair_columns = pair_columns + batch_index * NUM_ROWS
        tl.store(pair_rows + lane, 0, mask=row_mask)
        tl.store(pair_columns + lane, 0, mask=row_mask)

    # Every solver row is assigned once. Sterbenz's lemma guarantees exact subtraction
    # when positive finite costs are within a factor of two of their row minimum.
    # If any row is unsafe, keep the original search arithmetic for the whole matrix.
    can_reduce = True
    invalid = False
    # A short pre-pass is unrolled so the compiler can overlap the independent row reductions.
    if NUM_ROWS <= 64:
        for reduce_row in tl.static_range(NUM_ROWS):
            row_ok, row_invalid = _prepass_row(cost, rowmin, reduce_row, lane, column_mask, NUM_COLUMNS)
            can_reduce = can_reduce & row_ok
            invalid = invalid | row_invalid
    else:
        for reduce_row in tl.range(0, NUM_ROWS, num_stages=1):
            row_ok, row_invalid = _prepass_row(cost, rowmin, reduce_row, lane, column_mask, NUM_COLUMNS)
            can_reduce = can_reduce & row_ok
            invalid = invalid | row_invalid
    # Bit 1 of the shared flag marks a NaN or negative-infinite entry; the host reads it with bit 0.
    tl.atomic_or(infeasible, 2, mask=invalid, sem="relaxed", scope="gpu")
    # Order workspace initialization and row minima before the search's cross-lane reads.
    tl.debug_barrier()

    # The pre-pass finalized both the minima and their mask before the barrier above.
    row_offsets = tl.load(rowmin + lane, mask=row_mask & can_reduce, other=0.0)
    # Initial search state depends only on the shape, lanes and dtype, with no workspace access.
    initial_scan_positions = NUM_COLUMNS - lane - 1
    empty_scan = tl.zeros((BLOCK_N,), tl.int1)
    empty_path = tl.full((BLOCK_N,), -1, tl.int32)
    potential_dtype: tl.constexpr = tl.float64 if IS_FP64 else tl.float32
    potential_bits: tl.constexpr = tl.int64 if IS_FP64 else tl.int32
    initial_path_costs = tl.full((BLOCK_N,), float("inf"), potential_dtype)
    empty_row_costs = tl.zeros((BLOCK_N,), potential_dtype)
    # Earlier searches can reach only their own row and previously matched rows, so this row's potential starts at zero.
    initial_potential = tl.full((), 0.0, potential_dtype)

    failed = False
    for current_row in tl.range(0, NUM_ROWS, num_stages=1):
        scanned_rows = empty_scan
        scanned_columns = empty_scan
        active_columns = column_mask
        scan_positions = initial_scan_positions
        path = empty_path
        shortest_path_costs = initial_path_costs
        scanned_row_costs = empty_row_costs

        sink = -1
        # Potentials are stable from the preceding barrier to the updates after this search.
        # Mask the current row to avoid a vector read of the location written by the scalar update.
        other_rows = row_mask & (lane != current_row)
        row_potentials = tl.load(u_lanes, mask=other_rows, other=0.0)
        column_potentials = tl.load(v_lanes, mask=column_mask, other=0.0)
        row_terms = tl.join(row_potentials, row_offsets).to(potential_bits, bitcast=True)
        # Augmentation writes these matches only after the search, past its first barrier.
        matched_rows = tl.load(row4col_lanes, mask=column_mask, other=0)
        unmatched_columns = matched_rows == -1
        column_matches = tl.join(lane, matched_rows)

        min_value = initial_potential
        search_row = current_row
        num_remaining = NUM_COLUMNS

        # Wide matrices usually reach an unmatched sink early; do not execute
        # the remaining masked column-search iterations after that point.
        searching = True
        while searching:
            search_row_mask = row_mask & (lane == search_row)
            scanned_rows = scanned_rows | (search_row_mask & searching)
            candidate_mask = active_columns & searching
            previous_cost = shortest_path_costs
            # Only the search row contributes, so XOR selects both values with their bits intact.
            search_terms = tl.xor_sum(tl.where(search_row_mask[:, None], row_terms, 0), axis=0)
            search_potential, search_offset = tl.split(search_terms.to(potential_dtype, bitcast=True))
            reduced_cost = (
                min_value
                - search_potential
                # Apply the verified shift before adding the path and potential terms.
                + (
                    tl.load(
                        cost_columns + search_row * NUM_COLUMNS,
                        mask=candidate_mask,
                        other=float("inf"),
                    )
                    - search_offset
                )
                - tl.where(candidate_mask, column_potentials, 0.0)
            )
            improved = candidate_mask & (reduced_cost < previous_cost)
            candidate_cost = tl.where(improved, reduced_cost, previous_cost)
            shortest_path_costs = candidate_cost
            path = tl.where(improved, search_row, path)

            # The legacy solver scans a swap-removed ``remaining`` array. Track
            # each column's current scan position locally to preserve its exact
            # last-unmatched/first-matched tie rule without shared scratch writes.
            lowest = tl.min(
                tl.where(candidate_mask, candidate_cost, float("inf")),
                axis=0,
            )
            has_candidate = lowest != float("inf")
            step_valid = searching & has_candidate
            tied = candidate_mask & (candidate_cost == lowest)
            last_unmatched_position = tl.max(
                tl.where(tied & unmatched_columns, scan_positions, -1),
                axis=0,
            )
            first_tied_position = tl.min(
                tl.where(tied, scan_positions, NUM_COLUMNS),
                axis=0,
            )
            selected_position = tl.where(
                last_unmatched_position >= 0,
                last_unmatched_position,
                first_tied_position,
            )
            # Each active scan position names one column, so the same reduction can return its row.
            selected = candidate_mask & (scan_positions == selected_position)
            selected_column, selected_row = tl.split(tl.max(tl.where(selected[:, None], column_matches, -1), axis=0))
            selected_column = tl.where(step_valid, selected_column, 0)

            # A matched row enters the search tree through ``selected_column``.
            # Save that column's shortest cost by row now, avoiding a dynamic
            # gather from the loop-carried column vector after the search.
            matched_step = step_valid & (selected_row != -1)
            scanned_row_costs = tl.where(
                row_mask & (lane == selected_row) & matched_step,
                lowest,
                scanned_row_costs,
            )
            sink = tl.where(step_valid & (selected_row == -1), selected_column, sink)
            search_row = tl.where(
                matched_step,
                selected_row,
                search_row,
            )
            scanned_columns = scanned_columns | (column_mask & (lane == selected_column) & step_valid)
            last_index = num_remaining - 1
            last_column = tl.max(
                tl.where(active_columns & (scan_positions == last_index), lane, -1),
                axis=0,
            )
            scan_positions = tl.where(
                active_columns & (lane == last_column) & step_valid,
                selected_position,
                scan_positions,
            )
            active_columns = active_columns & ~((lane == selected_column) & step_valid)
            num_remaining = tl.where(step_valid, num_remaining - 1, num_remaining)
            min_value = tl.where(step_valid, lowest, min_value)
            searching = matched_step

        solved = sink != -1
        failed = failed | ~solved

        tl.store(u + current_row, initial_potential + min_value, mask=solved)
        visited_rows = scanned_rows
        update_row = solved & other_rows & visited_rows
        tl.store(u_lanes, row_potentials + min_value - scanned_row_costs, mask=update_row)

        update_column = solved & column_mask & scanned_columns
        tl.store(
            v_lanes,
            column_potentials - min_value + shortest_path_costs,
            mask=update_column,
        )

        augmenting = solved
        augmenting_column = sink
        augmentation_steps = 0
        # Recover only the actual path while retaining the row-count safety cap.
        while augmenting & (augmentation_steps < NUM_ROWS):
            safe_column = tl.where(augmenting, augmenting_column, 0)
            augmenting_row = tl.max(
                tl.where(column_mask & (lane == safe_column), path, -1),
                axis=0,
            )
            safe_row = tl.where(augmenting, augmenting_row, 0)
            previous_column = tl.load(col4row + safe_row)
            # Complete the old assignment read before overwriting it below.
            tl.debug_barrier()
            tl.store(row4col + safe_column, augmenting_row, mask=augmenting)
            tl.store(col4row + safe_row, augmenting_column, mask=augmenting)
            augmenting = augmenting & (augmenting_row != current_row)
            augmenting_column = tl.where(augmenting, previous_column, augmenting_column)
            augmentation_steps += 1
            # The next step can read assignments written by another lane in this step.
            tl.debug_barrier()

        # The next row or pair output consumes assignments and potentials written above.
        tl.debug_barrier()

    # Failed programs may share this address. The host reads it after the kernel finishes.
    tl.atomic_or(infeasible, 1, mask=failed, sem="relaxed", scope="gpu")

    if WRITE_PAIRS:
        # The last iteration's barrier ordered every assignment store before these loads.
        if TALL:
            # Solver columns are workers: keep the matched ones in order, each with its task. Every
            # task is matched in a feasible solve, so the count equals NUM_ROWS.
            assigned_task = tl.load(row4col + lane, mask=column_mask, other=-1)
            matched_worker = assigned_task != -1
            position = tl.cumsum(matched_worker.to(tl.int32), axis=0) - 1
            write = matched_worker & (position < NUM_ROWS)
            tl.store(pair_rows + position, lane.to(tl.int64), mask=write)
            tl.store(pair_columns + position, assigned_task.to(tl.int64), mask=write)
        else:
            assigned_column = tl.load(col4row + lane, mask=row_mask, other=-1)
            tl.store(pair_rows + lane, lane.to(tl.int64), mask=row_mask)
            tl.store(pair_columns + lane, assigned_column.to(tl.int64), mask=row_mask)


def _validate_mode(validation: ValidationMode) -> None:
    """Reject an unsupported private validation configuration."""
    if validation not in _VALIDATION_MODES:
        raise ValueError(f"Unknown Triton validation mode: {validation!r}.")


def _solver_cost_dtype(cost: torch.Tensor) -> torch.Tensor:
    """Preserve float64 costs and promote every other solver input to float32."""
    if cost.dtype == torch.float64:
        return cost
    return cost.to(torch.float32)


def _empty_assignment(cost: torch.Tensor) -> torch.Tensor:
    """Return the public assignment shape without launching a zero-size kernel."""
    batch_size, workers, _ = cost.shape
    return torch.full((batch_size, workers), -1, dtype=torch.long, device=cost.device)


# Elements between section starts. Triton compiles one binary per pointer-divisibility pattern, and
# a section start is only 16-byte aligned when its offset is, so an unpadded packed buffer would
# compile a new binary for batch sizes whose offsets differ in alignment.
_SECTION_ALIGNMENT = 4


def _padded(count: int) -> int:
    """Round an element count up so the next section starts on a 16-byte boundary."""
    return -(-count // _SECTION_ALIGNMENT) * _SECTION_ALIGNMENT


def _padded_total(counts: tuple[int, ...]) -> int:
    """Return the buffer length that holds sections of the given sizes at aligned starts."""
    return sum(_padded(count) for count in counts)


def _sections(buffer: torch.Tensor, counts: tuple[int, ...]) -> list[torch.Tensor]:
    """Slice one flat buffer into sections of the given sizes, each starting aligned."""
    sections, start = [], 0
    for count in counts:
        sections.append(buffer[start : start + count])
        start += _padded(count)
    return sections


# Use more lanes for wide, tall-enough solver shapes. RF-DETR's small solver row
# counts keep its launches on one warp.
_MULTI_WARP_COUNT = 4
_MULTI_WARP_MIN_BLOCK = 512
_MULTI_WARP_MIN_ROWS = 128


def _warp_count(rows: int, block_n: int) -> int:
    """Pick the warp count for a solver shape: several warps only for wide, tall-enough problems."""
    if block_n >= _MULTI_WARP_MIN_BLOCK and rows >= _MULTI_WARP_MIN_ROWS:
        return _MULTI_WARP_COUNT
    return 1


def _solve(
    cost: torch.Tensor,
    validation: ValidationMode,
    num_warps: int | None = None,
    pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
    tall: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the one-program-per-batch kernel and return both assignment views.

    The forced-warp tests use ``num_warps`` to override the shape heuristic. When
    provided, ``pairs`` holds two int64 outputs of shape ``(batch, rows)``.
    ``tall`` says the solver rows are the caller's tasks.
    """
    batch_size, rows, columns = cost.shape
    block_n = triton.next_power_of_2(columns)
    if num_warps is None:
        num_warps = _warp_count(rows, block_n)
    # One allocation holds every workspace as raw bytes: the float block (potentials and row
    # minima) and the int32 block (assignments and the infeasibility flag). The kernel initializes
    # all of it except the flag, which is the one element zeroed here.
    float_counts = (batch_size * rows, batch_size * columns, batch_size * rows)
    int_counts = (batch_size * rows, batch_size * columns, 1)
    float_bytes = _padded_total(float_counts) * cost.element_size()
    int_bytes = _padded_total(int_counts) * torch.int32.itemsize
    buffer = torch.empty(float_bytes + int_bytes, device=cost.device, dtype=torch.uint8)
    u, v, rowmin = _sections(buffer[:float_bytes].view(cost.dtype), float_counts)
    col4row, row4col, infeasible = _sections(buffer[float_bytes:].view(torch.int32), int_counts)
    infeasible.zero_()
    # The assignment-only specialization never dereferences these output pointer arguments.
    pair_rows, pair_columns = (col4row, col4row) if pairs is None else pairs

    _linear_assignment_kernel[(batch_size,)](
        cost,
        u,
        v,
        col4row,
        row4col,
        infeasible,
        rowmin,
        pair_rows,
        pair_columns,
        NUM_ROWS=rows,
        NUM_COLUMNS=columns,
        BLOCK_N=block_n,
        IS_FP64=cost.dtype == torch.float64,
        WRITE_PAIRS=pairs is not None,
        # Only the pair output reads `TALL`; passing it otherwise would compile a second binary for tall costs.
        TALL=tall and pairs is not None,
        num_warps=num_warps,
    )
    if validation != "off":
        # One read serves both checks: bit 1 is an invalid entry, bit 0 an infeasible problem.
        flags = int(infeasible.item())
        if flags & 2 and validation in {"full", "nonfinite_only"}:
            raise ValueError("matrix contains invalid numeric entries")
        if flags & 1 and validation in {"full", "infeasibility_flag_only"}:
            raise ValueError("cost matrix is infeasible")
    return col4row.view(batch_size, rows), row4col.view(batch_size, columns)


def _prepare(cost: torch.Tensor, validation: ValidationMode) -> torch.Tensor:
    """Check a CUDA cost and return it in the solver dtype; private modes never permit complex input."""
    _validate_mode(validation)
    if cost.ndim != 3:
        raise ValueError("Need 3-dimensional tensor with shape (B, W, T).")
    if not cost.is_cuda:
        raise ValueError("Triton linear assignment requires a CUDA tensor.")
    if cost.is_complex():
        raise TypeError("Complex costs are not supported.")
    # The kernel checks for NaN and negative infinity; `_solve` reads the result with the infeasibility flag.
    return _solver_cost_dtype(cost)


def _solve_oriented(
    cost: torch.Tensor, validation: ValidationMode, pairs: tuple[torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Solve with the smaller side as rows; return its row and column maps and whether the cost was tall.

    ``pairs`` is forwarded to the kernel, which then writes the caller's row-sorted pairs into it.
    """
    _, workers, tasks = cost.shape
    with torch.amp.autocast("cuda", enabled=False):
        if tasks < workers:
            # Rows are tasks here: `col4row` names each task's worker and `row4col` each worker's task.
            col4row, row4col = _solve(cost.transpose(1, 2).contiguous(), validation, pairs=pairs, tall=True)
            return col4row, row4col, True
        col4row, row4col = _solve(cost.contiguous(), validation, pairs=pairs)
        return col4row, row4col, False


def batch_linear_assignment(
    cost: torch.Tensor,
    *,
    validation: ValidationMode = "full",
) -> torch.Tensor:
    """Solve real CUDA costs; private validation modes never permit complex input."""
    cost = _prepare(cost, validation)
    batch_size, workers, tasks = cost.shape
    if batch_size == 0 or workers == 0 or tasks == 0:
        return _empty_assignment(cost)

    col4row, row4col, tall = _solve_oriented(cost, validation)
    # A tall cost returns the per-worker task map directly, without rebuilding it from `col4row`.
    return (row4col if tall else col4row).to(torch.long)


def batch_linear_assignment_indices(
    cost: torch.Tensor,
    *,
    validation: ValidationMode = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve real CUDA costs and return row-sorted ``(rows, cols)`` of static shape ``(B, min(W, T))``."""
    cost = _prepare(cost, validation)
    batch_size, workers, tasks = cost.shape
    if batch_size == 0 or workers == 0 or tasks == 0:
        empty = torch.zeros((batch_size, min(workers, tasks)), dtype=torch.long, device=cost.device)
        return empty, empty.clone()

    # The kernel writes the row-sorted pairs itself: a tall cost lists its matched workers in order,
    # as SciPy does, and a wide one its rows with their columns, so no host-side sort or copy runs.
    # Independent version counters let callers edit one output while autograd saves the other.
    shape = (batch_size, min(workers, tasks))
    rows = torch.empty(shape, dtype=torch.long, device=cost.device)
    cols = torch.empty_like(rows)
    _solve_oriented(cost, validation, pairs=(rows, cols))
    return rows, cols
