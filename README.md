<div align="center">

# torch-hungarian

**Batched linear assignment for PyTorch: the optimal one-to-one matching for thousands of cost matrices at once, with a Triton GPU solver and a SciPy fallback everywhere else.**

[![PyPI version](https://badge.fury.io/py/torch-hungarian.svg)](https://badge.fury.io/py/torch-hungarian) [![Modal GPU Tests](https://github.com/Borda/torch-hungarian/actions/workflows/dispatch_gpu-tests.yml/badge.svg?event=push)](https://github.com/Borda/torch-hungarian/actions/workflows/dispatch_gpu-tests.yml) [![Build Status](https://github.com/Borda/torch-hungarian/actions/workflows/ci_cpu-tests.yml/badge.svg)](https://github.com/Borda/torch-hungarian/actions) [![Downloads](https://img.shields.io/pypi/dm/torch-hungarian)](https://pepy.tech/project/torch-hungarian) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

[Install](#install) · [Quick start](#quick-start) · [How it works](#how-it-works) · [API](#api-reference) · [Backends](#backends-and-support) · [Performance](#performance) · [Integrations](#integrations) · [Development](#development) · [Legacy CUDA](#legacy-cuda-implementation-00x) · [Credits](#credits-and-project-scope) · [Citation](#citation)

</div>

> **Disclaimer: project scope and credit.** `torch-hungarian` is a fork of [torch-linear-assignment](https://github.com/ivan-chai/torch-linear-assignment) kept for practical use: a solver that is fast on supported GPUs, safe on every other device, and stable enough to be wired into third-party packages and projects. It builds on the work of others and does not replace it. The idea, the original compiled CUDA implementation (`0.0.x`) and the public API are Ivan Karpukhin's, and the import name `torch_linear_assignment` is unchanged so existing code keeps working. The Triton reimplementation (v0.1.0+), its GPU validation workflow and the benchmark harness are new work by the maintainer of this fork, [@Borda](https://github.com/Borda), who also contributed the Triton backend to the upstream project ([upstream pull request 33](https://github.com/ivan-chai/torch-linear-assignment/pull/33)). See [Credits and project scope](#credits-and-project-scope).

## At a glance

|                              |                                                                                                                                                                                   |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **What it solves**           | For each cost matrix in a batch of shape `(B, W, T)`, find `min(W, T)` one-to-one worker–task pairs with the lowest total cost.                                                   |
| **Where it runs**            | CPU through SciPy (the reference path); Linux NVIDIA GPUs with compute capability 8.0 or newer through a lazily compiled Triton kernel; any other device through a host fallback. |
| **Same answer as SciPy**     | Assignments match `scipy.optimize.linear_sum_assignment` exactly on the benchmarked workloads.                                                                                    |
| **Output**                   | `torch.long` tensors on the input's device: a `(B, W)` assignment with `-1` for an unmatched worker, or SciPy-style `(row_ind, col_ind)` index pairs.                             |
| **Built for training loops** | After warm-up, `batch_linear_assignment_indices(..., validate="off")` supports CUDA graph capture for inputs routed to Triton. The cost can require gradients.                    |
| **Install**                  | `pip install torch-hungarian`, imported as `torch_linear_assignment`. Pure source: no CUDA compilation.                                                                           |

## Install

Python 3.10 or newer is required. Install v0.2.0 or any newer release from PyPI:

```bash
python -m pip install "torch-hungarian>=0.2.0"
```

<details>
<summary>Other ways to install: latest, development version, editable checkout, legacy CUDA line</summary>

| Need                                         | Command                                                                                                                     |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Latest release                               | `python -m pip install torch-hungarian`                                                                                     |
| Minimum version, for dependency declarations | `torch-hungarian>=0.2.0`                                                                                                    |
| Current development version                  | `python -m pip install "torch-hungarian @ git+https://github.com/Borda/torch-hungarian.git@develop"`                        |
| Local checkout, editable                     | `python -m pip install -e .` from the repository root                                                                       |
| Legacy compiled CUDA line, T4 included       | `python -m pip install "torch-linear-assignment==0.0.6"`, see [Legacy CUDA implementation](#legacy-cuda-implementation-00x) |

</details>

Runtime requirements: `torch>=2.0.0` and `scipy>=1.6.0`. On Linux `x86_64` the package also declares `triton`, which is imported only when a supported CUDA input arrives; the kernel itself needs PyTorch 2.4 or newer.

The distribution is named `torch-hungarian`, while the import name stays `torch_linear_assignment`. Keeping the import name means code written against the upstream project, and against `torch-hungarian==0.1.0rc0`, continues to work unchanged.

No editable install, local CUDA compilation, or `--no-build-isolation` flag is needed for normal use. On Linux, the package declares Triton through a platform marker and imports it lazily only for an eligible CUDA input. macOS and Windows installs remain usable through SciPy without requiring Triton.

### Release line and backends

The active release line is v0.1.0+. It uses Triton on validated Linux NVIDIA GPUs with compute capability 8.0 or newer and SciPy everywhere else. Unsupported CUDA inputs are solved by the SciPy CPU fallback and returned to the input device. The compiled CUDA extension belongs to the maintenance-only `0.0.x` line and is documented separately in [Legacy CUDA implementation (`0.0.x`)](#legacy-cuda-implementation-00x). If that backend needs a compatibility or correctness fix, the project can issue another `0.0.x` release without adopting the Triton overhaul.

## Quick start

```python
import torch
from torch_linear_assignment import batch_linear_assignment

cost = torch.tensor([
    8, 4, 7,
    5, 2, 3,
    9, 6, 7,
    9, 4, 8,
]).reshape(1, 4, 3)

assignment = batch_linear_assignment(cost)
print(assignment)
```

The output is:

```py
tensor([[ 0,  2, -1,  1]])
```

To get indices in the SciPy's format:

```py
from torch_linear_assignment import assignment_to_indices

row_ind, col_ind = assignment_to_indices(assignment)
print(row_ind)
print(col_ind)
```

The output is:

```py
tensor([[0, 1, 3]])
tensor([[0, 2, 1]])
```

Minimising is the default. To maximise a score, pass `-score` as the cost. A cost matrix does not have to be square: with more workers than tasks some workers are left unmatched (`-1`), and with more tasks than workers every worker is matched.

### Index pairs and validation modes

Release v0.2.0 adds `batch_linear_assignment_indices(cost)`. Both tensors in the returned `(row_ind, col_ind)` pair are `torch.long`, live on the input's device, and have the fixed shape `(B, min(W, T))`. On Triton, building those pairs from the solver output adds no host reads.

```python
from torch_linear_assignment import batch_linear_assignment_indices

row_ind, col_ind = batch_linear_assignment_indices(cost)
```

On the Triton path, the kernel records NaN, `-inf`, and infeasibility. `validate="full"` reads the combined flag once after launch and raises for invalid input before infeasibility. Empty inputs skip the solve. `validate="off"` skips host readback and error reporting, and invalid or infeasible costs return unspecified indices. SciPy-backed calls always validate.

### CUDA graphs

CUDA graph capture requires an eligible GPU and an input shape that [routes to Triton](#backends-and-support). CUDA calls routed to SciPy transfer the cost to the host and cannot be captured. Warm up on a side stream before capturing and replaying:

```python
import torch
from torch_linear_assignment import batch_linear_assignment_indices

static_cost = torch.rand(13, 300, 7, device="cuda")
warmup = torch.cuda.Stream()
warmup.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(warmup):
    batch_linear_assignment_indices(static_cost, validate="off")
torch.cuda.current_stream().wait_stream(warmup)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=warmup):
    rows, cols = batch_linear_assignment_indices(static_cost, validate="off")

next_cost = torch.rand_like(static_cost)
static_cost.copy_(next_cost)
graph.replay()  # rows and cols now hold the pairs for next_cost
```

## How it works

### What the problem is, and why argmin is not enough

A cost matrix says how expensive it is to give task `t` to worker `w`. The cheapest task of each worker, taken independently, usually sends several workers to the same task and leaves other tasks unused, so it is not a matching. **Linear assignment** finds the one-to-one matching with the lowest total cost. The Hungarian method and its shortest-augmenting-path variants solve it in polynomial time, and that is the algorithm family this package implements, batched over `B` independent problems.

<p align="center">
  <img src="docs/assets/linear-assignment.svg" alt="Animation of a 3 by 3 cost matrix. Picking the cheapest task per worker sends workers 0 and 1 to task 0 and leaves task 2 unused, which is not a valid matching. Linear assignment instead chooses the one-to-one matching with the lowest total cost, 5 plus 2 plus 4 equals 11." width="940">
</p>

### How the problem is solved

The solver adds the workers one at a time and keeps a matching that is the cheapest possible for the workers added so far. It keeps a price for every worker (`u`) and every task (`v`), starting at zero. The reduced cost of an edge is `cost - u - v`; an edge with reduced cost 0 is *tight* and is a candidate for the matching, and costs may be negative, so reduced costs can start below zero while the search is still raising prices. For each new worker it reads the row of costs, picks the cheapest reduced cost, and checks whether that task is free. If it is, the worker takes it and the choice is locked. If another worker already holds it, the search follows the tight edges to see whether that worker can move, raising prices by the smallest amount that makes a new edge tight, until it reaches a free task. Flipping the path then moves every worker on it to its next task, so an earlier choice can be revised. At the end the prices are a certificate: no reduced cost is negative and the sum of all prices equals the total cost of the matching, so no cheaper matching exists. This is the shortest-augmenting-path form of the Hungarian method that SciPy and the Triton kernel both use.

<p align="center">
  <img src="docs/assets/hungarian-steps.svg" alt="Animation of the solver on a 3 by 3 cost matrix. Each worker in turn reads its row, picks its cheapest cost and locks the task if it is free. When the task is locked by another worker, prices are raised along an alternating path until a free task is reached and the path is flipped. The final matching costs 5 plus 2 plus 4 equals 11, and the prices sum to the same 11, which proves it is optimal." width="940">
</p>

### Why a Triton kernel instead of a CPU loop

SciPy solves one problem at a time on one core. Calling it for a CUDA batch means copying the whole batch to the host, solving the problems in turn, and copying the answer back. The Triton kernel keeps the batch on the GPU, starts one program per problem so the problems run at the same time, and vectorises the scan over the candidate columns inside each step. It also stops a shortest-path search as soon as an augmentation reaches an unmatched sink, and launches 4 warps per problem on large shapes (a column block of at least 512 and at least 128 rows) and one warp otherwise.

<p align="center">
  <img src="docs/assets/cpu-vs-triton.svg" alt="Animation with two lanes of eight small cost matrices. In the CPU lane one core solves the matrices one after another. In the GPU lane one Triton program per matrix scans its columns at the same time, and all eight finish long before the CPU lane." width="940">
</p>

### How a call picks its backend

<p align="center">
  <img src="docs/assets/backend-selection.svg" alt="Flowchart of backend selection. A CPU tensor uses SciPy on the CPU. MPS, XPU and other devices use SciPy on the host and return the result on the input device. A CUDA tensor on Linux with an NVIDIA GPU of compute capability 8.0 or newer, Torch 2.4 or newer and Triton available continues to the tiny-batch check; otherwise the call warns once and uses SciPy on the host. Tiny batches (B equals 1, or B equals 2 with max of W and T at most 64, or B at most 4 with max of W and T at most 32) use SciPy on the host without a warning; every other batch uses the Triton kernel on the GPU. A cost with B, W or T equal to 0 returns without a solve on any of these routes." width="900">
</p>

## API reference

Cost tensors have shape `(B, W, T)`: `B` independent problems, `W` workers (rows) and `T` tasks (columns). All functions are imported from `torch_linear_assignment`.

| Function                                                    | Returns                                                                                                                                  | Use it when                                                                                                                                                                                                                                      |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `batch_linear_assignment(cost)`                             | `assignment`, a `torch.long` tensor of shape `(B, W)`: the task of each worker, or `-1` if the worker is unmatched                       | You want the per-worker view, as in the upstream project                                                                                                                                                                                         |
| `assignment_to_indices(assignment)`                         | `(row_ind, col_ind)`, each `(B, K)` with `K` matches per problem                                                                         | You need SciPy-style pairs from an existing assignment. Synchronises with the host to size its output, so it cannot be captured in a CUDA graph. Raises `ValueError("Inconsistent matching sizes.")` if the problems have different match counts |
| `batch_linear_assignment_indices(cost, *, validate="full")` | `(row_ind, col_ind)`, each `torch.long` on the input's device with fixed shape `(B, min(W, T))`; `row_ind` is sorted within each problem | You want pairs directly, in a training loop or a CUDA graph. Added in v0.2.0                                                                                                                                                                     |

`validate` accepts `"full"` (default) and `"off"`, described under [Index pairs and validation modes](#index-pairs-and-validation-modes). `torch_linear_assignment.__version__` holds the installed version.

Validation errors depend on the call path. Shape, dtype and validation mode errors apply everywhere. Numeric and infeasibility errors apply to checked Triton calls and SciPy-backed calls.

| Condition                                               | Raised                                                  |
| ------------------------------------------------------- | ------------------------------------------------------- |
| Complex cost dtype, including empty batches             | `TypeError("Complex costs are not supported.")`         |
| Cost with the wrong rank                                | `ValueError`                                            |
| `NaN` or `-inf` entries                                 | `ValueError("matrix contains invalid numeric entries")` |
| Forbidden edges prevent a matching of `min(W, T)` pairs | `ValueError("cost matrix is infeasible")`               |
| Unknown `validate` value                                | `ValueError`                                            |

## Backends and support

The public API is `batch_linear_assignment(cost)` and `batch_linear_assignment_indices(cost)` with cost shape `(B, W, T)`. Assignments have shape `(B, W)`, use `torch.long`, and contain `-1` for an unmatched worker.

| Input and runtime                                                                                 | Backend and behavior                                                                                                                                   |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| CPU input on any supported OS                                                                     | SciPy on CPU. This remains the reference path.                                                                                                         |
| Linux NVIDIA GPU with compute capability 8.0 or newer, Torch >= 2.4, and Triton available         | Lazy Triton CUDA backend, except for the small batches described below, which SciPy solves on the host. The first call can include Triton compilation. |
| CUDA input on an unsupported OS or GPU (including T4), or with missing/ineligible Triton or Torch | Warn once, solve with SciPy on CPU, and return the assignment on the input device.                                                                     |
| MPS, XPU or other non-CUDA accelerator input                                                      | Solve with SciPy on CPU and return the assignment on the input device without a CUDA fallback warning.                                                 |

A CUDA input on a supported GPU is still solved on the host, without the fallback warning, when the batch is too small to pay for a launch: one problem, two problems with `max(W, T) <= 64`, or up to four problems with `max(W, T) <= 32`. The rule assumes SciPy wins there even after the transfers; no in-tree benchmark measures the thresholds. The result returns on the input's device either way. Call the private Triton backend directly if you need the kernel at those sizes.

A cost with nothing to match, meaning `B`, `W` or `T` equal to `0`, is valid and returns without a solve on every route in the table above. `batch_linear_assignment` returns shape `(B, W)` filled with `-1`, and `batch_linear_assignment_indices` returns two tensors of shape `(B, min(W, T))`, all on the input's device. Since v0.3.0 the SciPy-backed routes also skip the host copy and the per-problem SciPy calls. Rank, dtype and `validate` errors still apply, and a CUDA input that cannot use Triton still triggers the fallback warning.

The solver promotes `float16`, `bfloat16`, and integer costs to `float32`; `float64` costs remain `float64`. Triton execution disables autocast, so precision already lost before entry cannot be recovered.

Costs may require gradients; solving leaves their autograd graph intact and returns non-differentiable integer assignments. Complex costs raise `TypeError("Complex costs are not supported.")` on every backend, including empty batches.

For checked Triton calls and SciPy-backed calls, `NaN` and `-inf` raise `ValueError("matrix contains invalid numeric entries")`. `+inf` represents a forbidden edge. If there is no feasible matching of `min(W, T)` pairs, the call raises `ValueError("cost matrix is infeasible")`. The unchecked Triton indices path leaves the device checks in place and skips host readback and error reporting.

### Practical notes

- **The first call can compile.** A fresh process may compile the kernel on its first call. With a populated disk cache, the measured private adapter first call took about 0.4 s on the A100 and H100 and about 1.2 s on the L4. See [Cache-state first-call comparison](#cache-state-first-call-comparison) for the timing scope. Specialization uses the solver shape, GPU target, dtype, pointer alignment, warp count, and output mode. Pair output has separate tall and wide variants. Batch size alone does not trigger a new specialization. Warm up each solver shape and output variant you intend to use outside timed or latency-sensitive code.
- **Several GPUs.** A cost on any CUDA device is solved on that device, with no `torch.cuda.device(...)` context needed and non-default streams supported. A two-device acceptance test runs in CI.
- **Ties.** When several assignments have the same total cost, the one returned can differ from SciPy's. Compare objective values, not indices, on tied costs.
- **Large batches.** Per-batch offsets use 64-bit arithmetic, so a large batch no longer wraps its addresses at 2^31 elements.
- **float32 accuracy with large offsets.** When every row's subtraction is exact, the Triton search subtracts each row's minimum, so float32 costs with a large common offset keep an assignment that matches SciPy's. A matrix with any row outside that condition uses the original search arithmetic.
- **Autograd.** The returned assignment is integer and not differentiable. If you need gradients, index the cost with the returned pairs: `cost.gather(2, ...)` or advanced indexing keeps the graph.
- **Pinning inside another project.** A package that depends on this one by an exact version does not receive newer releases until that pin is relaxed. RF-DETR v1.12.0 and v1.12.1 pin `torch-hungarian==0.1.0rc0` in their `train` extra. RF-DETR's `develop` branch has depended on the upstream `torch-linear-assignment` distribution since its pull request 1736, and both distributions provide the import `torch_linear_assignment`, so an environment can hold only one of them.

## Performance

Unless a section states otherwise, the numbers below follow one convention. They are batch-208 `float32` problems on real GPUs and every assignment matched SciPy exactly. Each timing cell is `transpose / square / direct` in milliseconds for the shapes `300 x 100`, `300 x 300` and `300 x 600` (`workers x tasks`). Ratios above `1.0x` mean Triton is faster. Values are rounded to one decimal.

### Measurements at `52e32fe`

The `readme` preset ran through Modal with full validation (`validation=full`) and five fresh-process rounds. The GPU columns report the private Triton adapter lane (`triton/full`). The harness measures public API latency separately in `public_cuda/triton`.

- **`first, cached`** is the first call of a fresh process whose Triton cache already holds the compiled kernels (a throwaway process compiles into the cache first, then the measured process starts fresh). It includes loading the kernels from disk and the first launch. The private adapter is slower than SciPy for every transpose and direct case. For the square case it is faster on A100 and H100 and slower on L4.
- **`warm`** is the median of the timed repetitions after warm-up, the number that matters in a loop. It comes from the same run as the `first, cached` row of that GPU, so SciPy and Triton ran on the same host.

| GPU / timing         | SciPy CPU [ms]       | Private Triton adapter [ms] | SciPy / private Triton  |
| -------------------- | -------------------- | --------------------------- | ----------------------- |
| L4 (first, cached)   | 74.0 / 783.8 / 426.2 | 1196.5 / 1208.3 / 1230.0    | 0.06x / 0.65x / 0.35x   |
| L4 (warm)            | 71.6 / 785.1 / 422.4 | 1.4 / 6.9 / 3.6             | 51.1x / 113.8x / 117.3x |
| A100 (first, cached) | 51.0 / 630.6 / 317.4 | 382.4 / 398.2 / 397.8       | 0.13x / 1.58x / 0.80x   |
| A100 (warm)          | 50.0 / 628.6 / 314.3 | 1.4 / 10.0 / 2.9            | 35.7x / 62.9x / 108.4x  |
| H100 (first, cached) | 54.1 / 556.3 / 321.7 | 419.7 / 408.0 / 421.5       | 0.13x / 1.36x / 0.76x   |
| H100 (warm)          | 52.1 / 554.1 / 324.3 | 0.9 / 5.8 / 2.0             | 57.9x / 95.5x / 162.2x  |

Warm speedups over SciPy span `35.7x` to `162.2x` with exact assignment parity in every row. The three GPUs are an NVIDIA L4, an NVIDIA A100-SXM4-40GB and an NVIDIA H100 80GB HBM3. All six runs are GitHub Actions runs at commit `52e32fe`, the merge of the host-overhead pull request. The cached rows come from [L4 `46090230990`](https://github.com/Borda/torch-hungarian/actions/runs/46090230990), [A100 `46125879842`](https://github.com/Borda/torch-hungarian/actions/runs/46125879842) and [H100 `46090346243`](https://github.com/Borda/torch-hungarian/actions/runs/46090346243). The A100 cached run is a rerun, because the first attempt failed on a Modal rate limit before it measured anything. The records are source-bound JSONL. These runs predate the restored compile-time dimensions in pull request 14 (`9a0ea8a`), so v0.2.0 timings can differ.

For example, the H100 run reports public API cached first-call medians of `469.2 / 505.8 / 498.8` ms and warm medians of `1.0 / 5.9 / 2.1` ms. The A100 run reports public API cached first-call medians of `474.9 / 487.0 / 474.6` ms and warm medians of `1.5 / 10.2 / 3.0` ms. The L4 run reports `1300.3 / 1310.8 / 1310.6` ms and `1.5 / 7.0 / 3.6` ms. All three runs report exact parity for every shape across five rounds.

Compare these rows with earlier README numbers carefully. SciPy ran on a different Modal host for each run, and on the L4 it was about 50% slower than in the earlier run, so the L4 ratios are not comparable with the older ones. The L4 cached first call also rose from about `0.4` s to about `1.2` s between the earlier run and this one; the cause has not been investigated.

SciPy ran on the Modal host CPU. The harness records its identity in `run_metadata.system.cpu_model` and may fall back to a generic processor or architecture value. Compare SciPy across runs only when their recorded CPU models match. The benchmark lane uses the requested GPU type for each row.

#### Cache-state first-call comparison

The table compares first-call medians from separate fresh-process runs with empty and populated Triton caches. Each cell lists `transpose / square / direct` in milliseconds. The difference estimates the change in end-to-end first-call latency across the two cache states.

| GPU  | First call, empty cache [ms] | First call, cached [ms]  | Empty minus populated [ms] |
| ---- | ---------------------------- | ------------------------ | -------------------------- |
| L4   | 2653.4 / 2407.2 / 2493.6     | 1196.5 / 1208.3 / 1230.0 | 1457 / 1199 / 1264         |
| A100 | 1604.2 / 1378.2 / 1443.3     | 382.4 / 398.2 / 397.8    | 1222 / 980 / 1046          |
| H100 | 1403.8 / 1212.8 / 1299.3     | 419.7 / 408.0 / 421.5    | 984 / 805 / 878            |

The empty-cache column comes from GitHub Actions runs [`46090227529`](https://github.com/Borda/torch-hungarian/actions/runs/46090227529) (L4), [`46090234114`](https://github.com/Borda/torch-hungarian/actions/runs/46090234114) (A100) and [`46090342924`](https://github.com/Borda/torch-hungarian/actions/runs/46090342924) (H100) at commit `52e32fe`, separate runs from the cached ones. Their differences include cache I/O, process and host differences, and any compilation work. On the A100 and H100 a populated cache cuts the first call to about `0.4` s. On the L4 it stays near `1.2` s.

### Warm latency across versions

<!-- Version tables: when a release is cut, rename the `develop` column to that version and add a new `develop` column for the next one. All columns of a table must come from one session per GPU; never paste numbers from another session beside them. To time an older release, commit its `src/` on top of the current benchmark harness on a throwaway branch and pass that commit as the `ab` reference, with the newer versions as the candidate and in `--extra-candidates`. -->

Both tables time the public `batch_linear_assignment` call with full validation on `float32` costs. Each cell lists `L4 / A100 / H100`, and lower is faster. All three columns come from one session per GPU that ran `0.1.0`, `0.3.0`, `0.2.0` and then `0.1.0` again on the same host, over five fresh-process rounds.

#### Wide shapes

| `batch x workers x tasks`        | `0.1.0` [ms]          | `0.2.0` [ms]          | `0.3.0` [ms]          |
| -------------------------------- | --------------------- | --------------------- | --------------------- |
| `208 x 300 x 300`                | 8.54 / 13.80 / 7.32   | 7.18 / 11.14 / 5.86   | 5.91 / 8.69 / 4.81    |
| `208 x 300 x 600`                | 4.94 / 6.15 / 3.15    | 2.89 / 3.02 / 1.95    | 2.75 / 2.75 / 1.79    |
| `208 x 512 x 512`                | 22.03 / 34.59 / 18.52 | 16.48 / 23.93 / 12.62 | 14.03 / 18.17 / 10.38 |
| `832 x 300 x 60`                 | 2.07 / 1.20 / 0.81    | 1.64 / 1.08 / 0.92    | 1.68 / 1.12 / 0.84    |
| median ratio to previous version | —                     | 0.77 / 0.75 / 0.74    | 0.90 / 0.85 / 0.87    |

#### RF-DETR shapes

RF-DETR matches `300` queries against a small number of targets. Each row is the mean time over the six shapes with those target counts, over batches of `52`, `208` and `624`.

| targets per image                | `0.1.0` [ms]       | `0.2.0` [ms]       | `0.3.0` [ms]       |
| -------------------------------- | ------------------ | ------------------ | ------------------ |
| `1`, `2`                         | 0.52 / 0.34 / 0.29 | 0.42 / 0.27 / 0.24 | 0.44 / 0.27 / 0.25 |
| `5`, `10`                        | 0.67 / 0.38 / 0.34 | 0.52 / 0.33 / 0.28 | 0.55 / 0.32 / 0.29 |
| `20`, `30`                       | 0.84 / 0.50 / 0.42 | 0.70 / 0.46 / 0.35 | 0.72 / 0.47 / 0.36 |
| median ratio to previous version | —                  | 0.80 / 0.85 / 0.84 | 1.02 / 1.00 / 1.02 |

Do not read the RF-DETR gap between `0.2.0` and `0.3.0` from this table: each session ran `0.3.0` before `0.2.0` and did not repeat `0.2.0`. Separate runs timed the `0.3.0` solver against `0.2.0` and closed with a `0.2.0` repeat. Their median ratios were `0.997` on the A100 ([run `47196432837`](https://github.com/Borda/torch-hungarian/actions/runs/47196432837)), `1.001` on the H100 ([run `47397531367`](https://github.com/Borda/torch-hungarian/actions/runs/47397531367)) and `1.009` on the L4 over fifteen rounds ([run `47312849960`](https://github.com/Borda/torch-hungarian/actions/runs/47312849960)), with worst shapes of `1.019`, `1.024` and `1.055`. Against the closing `0.2.0` repeat the same medians are `1.007`, `1.000` and `1.015`, so a cost of about `1%` on the A100 and the L4 is not ruled out. A shorter nine-round L4 run read a median of `1.034` and a worst shape of `1.077` ([run `47218754014`](https://github.com/Borda/torch-hungarian/actions/runs/47218754014)). The H100 and fifteen-round L4 runs timed only the RF-DETR shapes, so their logs score those shapes against the speed-gain threshold and report `FAIL`; read their ratios as a check for a slowdown.

Every assignment matched SciPy exactly. The last row of each table is the median, over the table's shapes, of each version's time divided by the time of the version in the column before it. Single shapes move more than that: the repeat of `0.1.0` that closes each session reads from `0.78` to `1.03` of its first pass, and a few shapes read slower than `0.1.0`, namely `832 x 300 x 60` on the H100 (`1.13` for `0.2.0`, `1.03` for `0.3.0`) and `624 x 300 x 20` on the A100 (`1.04` for `0.3.0`). The table runs are GitHub Actions runs [L4 `47371059263`](https://github.com/Borda/torch-hungarian/actions/runs/47371059263), [A100 `47371066179`](https://github.com/Borda/torch-hungarian/actions/runs/47371066179) and [H100 `47382249448`](https://github.com/Borda/torch-hungarian/actions/runs/47382249448). The `0.3.0` column was measured before the version bump, at commit `0fe8c8f`, whose solver code is the one released as v0.3.0. Both earlier releases ran their own `src/` under the current benchmark harness: `0.1.0` from commit `881e5c3`, whose `src/` is identical to the `0.1.0` release tag, and `0.2.0` from its release tag.

### Hardware coverage

| GPU                                      | SciPy reference comparison                                          | Triton validation                                                         |
| ---------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| NVIDIA L4 (`sm_89`)                      | Exact in all 18 rows (`52e32fe`); all 30 cases earlier (`eee95ffc`) | `78/78` tests pass (`eee95ffc`)                                           |
| NVIDIA A10 and A10G (`sm_86`)            | not benchmarked                                                     | 348 pass, 5 skipped; the 2 two-GPU tests pass on two A10 GPUs (`ed522be`) |
| NVIDIA A100 (`sm_80`)                    | Exact in all 18 rows (`52e32fe`); all 30 cases earlier (`eee95ffc`) | `78/78` tests pass (`eee95ffc`)                                           |
| NVIDIA H100 (`sm_90`)                    | Exact in all 18 rows (`52e32fe`)                                    | 348 pass, 5 skipped (`ed522be`)                                           |
| NVIDIA RTX PRO 6000 Blackwell (`sm_120`) | Exact in all 30 cases (`eee95ffc`)                                  | `78/78` tests pass (`eee95ffc`)                                           |

The latest recorded test runs are GitHub Actions runs `45293142742` (A10, A10G) and `45343270651` (H100), both at `ed522be`. They predate the compiled tests added since, so they do not cover the v0.2.0 commit. The 5 skipped tests are the 3 MPS tests, which need Apple hardware, and the 2 two-GPU tests, which need a second device and pass in the two-GPU leg. The suite has grown since the `78/78` runs, so the counts differ. The hosted test lane asks Modal for an L4 and accepts an A10 or L40S when no L4 is free, which is why the current runs name A10 hardware. The L4 and A100 test counts and the RTX PRO 6000 rows have not been re-run at the current commit.

<details>
<summary><b>Historical author-run measurements (commit <code>eee95ffc</code>, 2026-08-20)</b></summary>

Evidence captured on 2026-08-20 at commit `eee95ffc` (`perf(triton): terminate completed augmentations early`). These rows use an older harness, so they are not directly comparable with the current measurements. `first, shared` is the first call for that case in the shared benchmark process. It is not an isolated compilation measurement: earlier shapes and dtypes can populate driver, process, and Triton disk caches. The three notebooks also predate the fresh-process benchmark-integrity harness described below, so these measurements are provisional author-run evidence rather than the final cold-performance record, and they carry no self-authenticating JSONL provenance.

| GPU / timing             | SciPy CPU [ms]       | Triton [ms]      | SciPy / Triton          |
| ------------------------ | -------------------- | ---------------- | ----------------------- |
| L4 (first, shared)       | 71.8 / 788.6 / 421.9 | 1.0 / 7.6 / 4.3  | ~71.8x / 103.8x / 98.1x |
| L4 (warm)                | 71.3 / 782.5 / 422.8 | 1.0 / 7.6 / 4.4  | 71.3x / 103.5x / 96.4x  |
| A100 (first, shared)     | 74.8 / 788.6 / 430.3 | 1.3 / 11.6 / 4.3 | ~57.5x / 68.0x / 100.1x |
| A100 (warm)              | 73.9 / 788.4 / 431.9 | 1.3 / 11.6 / 4.4 | 56.7x / 67.7x / 99.1x   |
| RTX 6000 (first, shared) | 32.1 / 409.8 / 204.8 | 0.7 / 5.5 / 2.2  | ~45.9x / 74.5x / 93.1x  |
| RTX 6000 (warm)          | 32.3 / 410.1 / 204.8 | 0.5 / 5.4 / 2.2  | 60.8x / 75.8x / 94.4x   |

`~` marks ratios derived from the displayed timings. The Triton implementation parallelizes batch items and vectorizes each current candidate-column scan. Commit `eee95ffc` also terminates the shortest-path search when an augmentation finds an unmatched sink. This removes the post-completion iterations that dominated direct matrices. Against the same-machine SciPy CPU reference, representative warm Triton speedups in these historical rows span `56.7x`--`103.5x` while retaining exact assignment parity. Publication-grade cold claims require a source-bound, five-process rerun on each advertised GPU class.

</details>

<details>
<summary><b>How the benchmarks are run and reproduced</b></summary>

GPU validation runs on hosted Modal GPUs through manual dispatch or a maintainer-applied pull request label, and the earlier measurements were author-run. The validation targets are Linux NVIDIA GPUs with compute capability 8.0 or newer (for example, L4, A100, H100, or RTX PRO 6000 Blackwell):

```bash
make validate   # correctness once; prints GPU metadata when available
make benchmark  # SciPy CPU and installed public CUDA; writes JSONL and a cold/warm table
make validate-gpu-multi  # strict two-device compiled-kernel acceptance
make benchmark-evidence  # validation overhead, memory, and isolated cold compilation
```

`make validate` prints Python/platform, Torch/CUDA, Triton, and GPU compute capability metadata when a CUDA device is visible. `make benchmark` separately measures the SciPy CPU reference and installed public CUDA backend, writes complete JSONL evidence, and prints a compact cold/warm table. A clean GPU metadata skip on macOS or a machine without CUDA is expected, but is not GPU evidence.

`make validate-gpu-multi` is fail-closed: it requires Linux, CUDA-enabled Torch 2.4 or newer, Triton, and at least two visible NVIDIA GPUs with compute capability 8.0 or newer. It prints every visible GPU and runs a compiled test with distinct inputs and non-default streams on two devices. A skipped ordinary pytest run does not satisfy this gate.

`make benchmark-evidence` runs the three primary batch-208 orientations in five fresh processes per validation mode. Each Triton worker receives a unique empty Triton cache, initializes CUDA, and transfers its input before timing. JSONL records retain the first solver call, raw warm samples, exact parity, and separate cold and warm CUDA allocation boundaries. With this checkout's fused validation, all four modes perform the same device checks. The three checked modes read the same flag once and differ in the errors they report. An older installed Triton build can perform extra validation outside the kernel. The four-mode records report whole-mode warm latency differences versus `off` and an interaction term over those mode costs. Missing modes, process rounds, backend execution, or GPU evidence make the command fail unless `--allow-incomplete` is explicitly used for diagnostics.

`make benchmark` is fail-closed by default. Missing GPU/backend execution, OOM, worker failure, identity mismatch, incomplete process rounds, and parity failure all exit nonzero. The one exception is a batch that the public call deliberately solves on the host (`scipy_host_routed`): it counts as complete, so a run made only of such batches, for example `make benchmark BENCHMARK_ARGS="--batches 1"` on a supported GPU, exits 0 without running the GPU solver, and its rows are never GPU acceptance evidence. `--allow-incomplete` is only for CPU-only diagnostics and never waives an exact-parity failure; its rows remain ineligible for performance acceptance. A CPU/GPU speedup is shown only when both lanes solved the same input over complete rounds and the public call ran the GPU solver. A GPU row whose comparison was refused reads `withheld`, with the reason listed under the table, and a row with nothing to compare reads `-`.

Each benchmark worker has a 900-second timeout covering process startup, compilation, and all timed calls. Override it with `--worker-timeout-seconds` using a positive finite number, for example `make benchmark BENCHMARK_ARGS="--worker-timeout-seconds 1800"`. A timed-out worker produces a `worker_timeout` record with its workload and timeout limit; it cannot satisfy performance acceptance.

Each case runs in a fresh interpreter; each Triton case also uses a unique empty Triton cache, unless `--cold-cache populated` first compiles into that cache in a throwaway process, so the measured process finds the kernels on disk. Cold is the first timed solver call after benchmark/package import and input setup. CUDA rows additionally complete context setup and input transfer before timing. Explicit private lanes resolve their backend module before timing; the default public lane includes any lazy backend import. Triton cold includes kernel compilation and execution, except with `--cold-cache populated`, where it includes loading the cached kernels and execution. The default three process rounds retain three raw cold samples and reverse backend order on alternating rounds. Warm CUDA samples are synchronized, device-resident solver latency. They include backend-adapter work, implementation validation when applicable, workspace allocation, execution, and result conversion, but exclude input generation/transfer, SciPy-oracle construction, and parity diagnostics. GPU driver and hardware state are observed, not reset.

Every cold, warmup, and timed result must exactly match the promoted SciPy assignment. JSONL records bind evidence to the benchmark Git revision/source digest, imported package origin/digest, executed backend module/digest, input digest, raw samples, CPU model, dependency versions, and available `nvidia-smi` driver/clock/power/temperature state. The console table is only a one-decimal summary, with one row per case: warm, kernel, and cold times are medians across process rounds, warm p95 is the worst round's, parity is exact only when every round was, and the JSONL keeps each round. The backend column names the lane and, when it differs, the implementation that ran, so the public call on a supported GPU reads `public_cuda/triton` and the private lane `triton`. Kernel-only time comes from CUDA events around a bare launch. It includes in-kernel validation and excludes wrapper-side checks, host readback, and error reporting. In this checkout, both invalid-entry and infeasibility detection run inside the kernel. The window starts on an idle device, so it also holds workspace allocation and launch overhead. On large shapes it can exceed the warm median of the `off` row.

Each worker also records its imported dispatch module in `assignment_module_origin` and `assignment_module_sha256`. `benchmark_git_dirty` reports `clean`, `dirty`, or `unavailable` for the benchmark's source checkout, independently of any supplied revision. Package/dispatch hashes describe the worker's imported files, which can belong to a separately installed legacy distribution.

The first Triton call may be slower because it includes cold compilation; measure cold compilation separately from warm execution. Do not generalize performance across GPU models or workloads. The active v0.1.0+ line requires the correctness, AMP/dtype, fallback, packaging, GPU, and warm-performance gates to pass on each advertised GPU class.

Do not publish a Triton-only timing as a speedup. Each performance report pairs the same seeded workload with its same-machine SciPy CPU baseline.

Run both cells on each fresh Colab GPU runtime and retain the two JSONL artifacts. The first installs the exact PyPI baseline; the second reinstalls, validates, and measures the checkout. Package and implementation expectations reject checkout shadowing or fallback execution.

```python
!git clone https://github.com/Borda/torch-hungarian.git
%cd torch-hungarian
!git checkout develop
!git rev-parse HEAD
!make install-legacy
!make benchmark BENCHMARK_ARGS="--label pypi-0.0.6 --expect-package-version 0.0.6 --expect-implementation legacy_cuda --process-rounds 5 --repetitions 30"
```

```python
!make validate
!make benchmark BENCHMARK_ARGS="--label current-triton --expect-package-version 0.3.0 --expect-implementation triton --process-rounds 5 --repetitions 30"
```

Pair only matching device, shape, dtype, seed, validation mode, and timing statistic when computing `SciPy / Triton` or `legacy / Triton`. Use `make benchmark-evidence` for the bounded batch-208 validation-overhead and memory run.

For kernel diagnosis, capture a trace separately from the timing run; profiler overhead must never be reported as benchmark latency. Batch 208 routes to Triton on a supported GPU. On an unsupported GPU the call falls back to SciPy and the checks below still pass, so confirm in the trace that the Triton kernel ran:

```python
import sys

import torch

from torch_linear_assignment import batch_linear_assignment

generator = torch.Generator().manual_seed(320)
cpu_cost = torch.randn((208, 300, 600), generator=generator, dtype=torch.float32)
expected = batch_linear_assignment(cpu_cost)
cost = cpu_cost.cuda()
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as profile:
    actual = batch_linear_assignment(cost)
torch.cuda.synchronize()
assert "torch_linear_assignment._triton" in sys.modules
assert torch.equal(actual.cpu(), expected)
profile.export_chrome_trace("triton-direct-b208-f32.json")
```

For direct benchmark-script options, the underlying command writes complete JSONL evidence to a run-specific file and prints a compact table containing the backend, validation mode, shape, status, cold/warm latency, and exact-parity result:

```bash
make benchmark
python benchmarks/benchmark.py --backends scipy,public_cuda --output benchmark-results.jsonl
```

The command exits nonzero if any invocation fails exact parity. The JSONL file retains replay diagnostics that the console table intentionally omits.

</details>

## Integrations

**RF-DETR.** [RF-DETR](https://github.com/roboflow/rf-detr) v1.12.1 uses `batch_linear_assignment` in its CUDA matcher and converts the result to index pairs itself. Release v0.2.0 adds `batch_linear_assignment_indices`, which returns those pairs directly, so the conversion in RF-DETR's `_solve_to_indices` can be dropped. RF-DETR's own matching problems are small (300 queries per group, 1 to about 30 targets), so the fixed cost of a call matters more than the kernel loop; the `rfdetr` benchmark preset measures exactly those shapes.

The notebook [`examples/rfdetr_integration.ipynb`](examples/rfdetr_integration.ipynb) shows how a training loop such as RF-DETR's moves from `batch_linear_assignment` plus its own index conversion to `batch_linear_assignment_indices`, checks that both return the same pairs, and times them on a GPU runtime.

The test suite includes `tests/integrations/`, which compares RF-DETR v1.12.1's batched solve with its per-problem SciPy matcher at training shapes and, on a GPU, checks RF-DETR's CUDA matcher against the host matcher. Install those tests with `make install-rfdetr`. The target runs on Linux only unless `RFDETR_ANY_PLATFORM=1` is set, because its `torchvision` pin installs torch 2.8.0 over the local build. The tests are skipped when `rfdetr` is not installed, and `make test-rfdetr` fails instead when it is missing.

## Development

```bash
git clone https://github.com/Borda/torch-hungarian.git
cd torch-hungarian
make install-dev     # editable install plus the test tooling
make test            # unit tests (tests/unittests, benchmarks/_tests), runs anywhere
```

| Target                    | What it does                                                                                                                                                                                                                           |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `make install`            | Editable pure-source install                                                                                                                                                                                                           |
| `make install-dev`        | `install` plus the test tooling                                                                                                                                                                                                        |
| `make install-rfdetr`     | `install-dev` plus `rfdetr`, then verifies the checkout is the imported copy (its `torchvision` pin installs torch 2.8.0 over the local build; CI covers this install on Linux only, and other platforms need `RFDETR_ANY_PLATFORM=1`) |
| `make install-legacy`     | Installs and verifies the exact PyPI v0.0.6 baseline, for cross-version benchmarks in a separate environment                                                                                                                           |
| `make test`               | Unit tests (`tests/unittests`, `benchmarks/_tests`)                                                                                                                                                                                    |
| `make test-rfdetr`        | RF-DETR integration tests; fails if `rfdetr` is missing                                                                                                                                                                                |
| `make validate-cpu`       | `install-dev` and `test`; runs anywhere                                                                                                                                                                                                |
| `make validate-gpu`       | GPU test and metadata lane; skips cleanly without a CUDA device                                                                                                                                                                        |
| `make validate-gpu-multi` | Two-GPU compiled Triton acceptance; fails unless two eligible GPUs are visible                                                                                                                                                         |
| `make validate`           | Correctness tests once, with GPU metadata when available                                                                                                                                                                               |
| `make benchmark`          | SciPy and available GPU comparisons, with JSONL and a cold/warm table                                                                                                                                                                  |
| `make benchmark-evidence` | Paired validation overhead, memory and isolated cold evidence                                                                                                                                                                          |
| `make benchmark-rfdetr`   | RF-DETR training shapes, with validation-off solver time                                                                                                                                                                               |
| `make benchmark-wide`     | Wide and square shapes, with validation-off solver time                                                                                                                                                                                |
| `make benchmark-readme`   | The batch-208 shapes of the performance table, five process rounds                                                                                                                                                                     |

Linting runs through `pre-commit`, not through `make`. Dependency groups in `pyproject.toml` (`test`, `develop`, `rfdetr`, `modal`) are for development and stay out of the published metadata.

**Repository layout.** `src/torch_linear_assignment/` holds the package; `tests/unittests/` the package's own tests; `tests/integrations/` the tests against downstream projects; `benchmarks/` the benchmark harness, the same-session revision comparison and their unit tests; `examples/` the notebooks; `.modal/` the hosted GPU runner; `.github/workflows/` the CPU CI and the GPU workflows.

**Hosted GPU CI.** GitHub's runners have no GPU, so the compiled-kernel tests run on [Modal](https://modal.com) GPUs. Pushes to `main` and `develop` run the GPU tests, and maintainers can start more runs by label or by hand:

| Trigger                                          | Runs                                                                                                                          |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| Label `run-gpu-tests` on a pull request          | The GPU test suite, plus the two-GPU tests on two GPUs, with the result commented on the pull request                         |
| Label `run-gpu-benchmarks` on a pull request     | The `rfdetr` and `wide` benchmark presets, with the table commented on the pull request                                       |
| Manual dispatch of `dispatch_gpu-tests.yml`      | The GPU tests on a chosen GPU, revision and list of device counts                                                             |
| Manual dispatch of `dispatch_gpu-benchmarks.yml` | A chosen preset (`all`, `rfdetr`, `wide`, `readme` or `ab`) on a chosen GPU and revision; `readme` and `ab` run only this way |

The runner, the GPU fallback rules, the required secrets and the cost notes are in [`.modal/README.md`](.modal/README.md). Compiled-kernel tests skip themselves on a machine without a supported GPU, so a green CPU run is not GPU evidence.

## Legacy CUDA implementation (`0.0.x`)

Release v0.0.6 contains the frozen, compiled plain-CUDA implementation. It is not the active default and should be pinned only when that legacy GPU path is explicitly required, including T4 (`sm_75`) execution:

```bash
python -m pip install "torch-linear-assignment==0.0.6"
```

The extension needs a compatible CUDA build environment and must include `sm_75`; the project does not promise a portable T4 wheel. Pinning it is also workload-dependent: in the recorded T4 comparison, SciPy was faster through batch 50, while legacy CUDA was materially faster for the tested batch-208 transpose and direct cases.

This fork carries no CUDA sources, so the legacy kernel can only be measured from its published `0.0.x` distribution; the sources remain in the upstream project and in this repository's history. In a separate baseline environment, `make install-legacy` installs the exact PyPI v0.0.6 baseline and fails if the checkout shadows that installed distribution. `make benchmark` then runs a copy of `benchmarks/benchmark.py` from outside the checkout, so the cross-version measurement targets the installed public CUDA backend rather than the working tree. Pair those results with the same shapes, dtypes, seed, GPU, and validation mode from the current Triton run.

The following author-run batch-208 FP32 comparison uses the same `transpose / square / direct` ordering as the main table. Ratios above `1.0x` mean Triton is faster; values are rounded to one decimal, and `~` marks ratios derived from separately displayed legacy and current-package timings.

| GPU / timing             | Legacy v0.0.6 [ms]   | Triton [ms]      | Legacy / Triton          |
| ------------------------ | -------------------- | ---------------- | ------------------------ |
| T4 (first, shared)       | 37.0 / 879.5 / 273.9 | —                | —                        |
| T4 (warm)                | 37.7 / 738.6 / 272.6 | —                | —                        |
| L4 (first, shared)       | 37.9 / 648.5 / 274.5 | 1.0 / 7.6 / 4.3  | ~37.9x / 85.3x / 63.8x   |
| L4 (warm)                | 37.8 / 652.5 / 273.3 | 1.0 / 7.6 / 4.4  | ~37.8x / 85.9x / 62.1x   |
| A100 (first, shared)     | 36.2 / 755.5 / 271.7 | 1.3 / 11.6 / 4.3 | ~27.8x / 65.1x / 63.2x   |
| A100 (warm)              | 36.2 / 731.3 / 271.6 | 1.3 / 11.6 / 4.4 | ~27.8x / 63.0x / 61.7x   |
| H100 (first)             | ?                    | ?                | ?                        |
| H100 (warm)              | ?                    | ?                | ?                        |
| RTX 6000 (first, shared) | 35.4 / 607.1 / 248.0 | 0.7 / 5.5 / 2.2  | ~50.6x / 110.4x / 112.7x |
| RTX 6000 (warm)          | 35.4 / 607.6 / 249.3 | 0.5 / 5.4 / 2.2  | ~70.8x / 112.5x / 113.3x |

Triton is faster in all 30 paired warm cases on each measured supported GPU; the weakest displayed ratio is about `27.8x`. T4 has no Triton timing because it is below the supported compute capability, and the legacy v0.0.6 baseline has not been run on H100, so its rows there stay `?`. The `first, shared` caveat from the historical measurements above applies equally here.

## Credits and project scope

The original project was written by Ivan Karpukhin and is published upstream as [ivan-chai/torch-linear-assignment](https://github.com/ivan-chai/torch-linear-assignment); the idea, the public API and the `0.0.x` compiled CUDA line remain his work. This fork continues the project as [Borda/torch-hungarian](https://github.com/Borda/torch-hungarian), maintained by [@Borda](https://github.com/Borda), who implemented the v0.1.0+ pure-source Triton backend, the GPU validation workflow, and the benchmark revamp, and who contributed the Triton backend to the upstream project ([upstream pull request 33](https://github.com/ivan-chai/torch-linear-assignment/pull/33)).

The aim of this fork is practical: a solver that is fast where the hardware allows, correct everywhere, and easy to connect to third-party packages and projects. It is not an attempt to take credit for or to replace the original work, and the import name stays `torch_linear_assignment` so that code written against the upstream project keeps working.

## Citation

The code was originally developed for the [HoTPP Benchmark](https://github.com/ivan-chai/hotpp-benchmark). If you use this code in your research project, please cite one of the following papers:

```
@article{karpukhin2026hotpp,
  title={HoTPP benchmark: Are we good at the long horizon events forecasting?},
  author={Karpukhin, Ivan and Shipilov, Foma and Savchenko, Andrey},
  journal={Neurocomputing},
  pages={132771},
  year={2026},
  publisher={Elsevier}
}

@inproceedings{karpukhin2026detecting,
  title={Detecting the future: All-at-Once event sequence forecasting with horizon matching},
  author={Karpukhin, Ivan and Savchenko, Andrey},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={27},
  pages={22536--22544},
  year={2026}
}
```
