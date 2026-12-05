# Modal GPU test lane

Hosted GitHub runners have no GPU, so the compiled Triton tests never execute in `ci_cpu-tests.yml`. This directory runs them on real NVIDIA hardware through [Modal](https://modal.com)'s serverless GPUs, following the pattern published in [Borda/affordable-GPU-CI](https://github.com/Borda/affordable-GPU-CI).

## Why it is fail-closed

Every test in `tests/unittests/test_triton.py` and `tests/integrations/test_rfdetr_gpu.py` skips itself when the host cannot honestly run a compiled kernel, and the CUDA tests in `tests/unittests/test_assignment.py` do the same. A GPU run that quietly skipped everything would report success while proving nothing, so `runner.py` checks eligibility before pytest starts and exits nonzero when the host does not qualify:

- an available CUDA device on a CUDA-enabled PyTorch build,
- PyTorch 2.4 or newer,
- the `triton` package,
- at least `--min-devices` devices with compute capability 8.0 or newer. CI sets it to the leg's device count.

A run in which pytest exits cleanly but no selected test passed also fails, with exit code 5 and a `NO TEST PASSED` line in the log. A test marked `xfail` that passes anyway (a non-strict XPASS) counts as a passing pytest outcome. The JUnit pass count does not identify which device the test used. An expected failure (XFAIL) counts as skipped. T4 (`sm_75`) therefore fails the gate rather than passing with a fully skipped suite. Use L4, A10, L40S, A100, or H100.

## Local use

```bash
python -m pip install --group modal
export MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=...

modal run .modal/runner.py
modal run .modal/runner.py --test-path tests/unittests/test_triton.py --pytest-args "-v -k compiled"
modal run .modal/runner.py --test-path tests/integrations/
MODAL_GPU=A100 modal run .modal/runner.py
MODAL_GPU=L4:2 modal run .modal/runner.py --min-devices 2
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run .modal/runner.py   # fresh workspace: pins the image builder
MODAL_GPU_FALLBACKS= modal run .modal/runner.py   # L4 only, no fallback
modal run .modal/runner.py --benchmark-preset rfdetr --benchmark-args "--process-rounds 1"
```

The container installs the project with the pinned `develop` and `rfdetr` dependency groups, so the GPU environment matches the hosted CPU snapshot except for the CUDA PyTorch and torchvision wheels (the CPU job installs both from the CPU index), and the image build fails unless the package is imported from the checkout. Set `MODAL_IMAGE_BUILDER_VERSION=2025.06` on a fresh Modal workspace: it can default to builder 2023.12, whose Debian 11 base no longer serves its security packages, so `apt-get install git` fails with a 404. Hosted CI sets the same pin. The default `tests/` path runs both `tests/unittests` and `tests/integrations`. The pytest log is mirrored to `test-outputs/pytest-output.log` next to the checkout; a `--benchmark-preset` run saves its records to `test-outputs/benchmark-<preset>.jsonl` and its printed table to `test-outputs/benchmark-<preset>.txt` instead.

## CI use

| Workflow                                        | Trigger                                                                                                            |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `.github/workflows/_modal-gpu-tests.yml`        | reusable; called by the two test workflows below                                                                   |
| `.github/workflows/_modal-gpu-benchmarks.yml`   | reusable; runs the presets and reports them, called by the two workflows below                                     |
| `.github/workflows/dispatch_gpu-tests.yml`      | push to `main` and `develop`, plus manual dispatch with a GPU type and a list of device counts                     |
| `.github/workflows/trigger-gpu-labels.yml`      | the `run-gpu-tests` label runs the tests and the `run-gpu-benchmarks` label runs the benchmarks, on a pull request |
| `.github/workflows/dispatch_gpu-benchmarks.yml` | manual dispatch with a GPU, preset and arguments                                                                   |

Required repository secrets: `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. Both hosted workflows set `MODAL_ENVIRONMENT=develop`, so the Modal workspace of those tokens needs an environment named `develop`; create it once with `modal environment create develop`. The label lanes also need the `run-gpu-tests` and `run-gpu-benchmarks` labels to exist; the report job of each run tries to remove the run's label, also when posting the report failed.

The test workflow runs one leg per device count. Leave `nb_devices` blank to run the whole suite on one GPU and the two marked isolation tests on two GPUs. A revision from before the `multi_device` marker (`f0ee6bd`) that has a two-GPU isolation test, such as v0.1.0, also defaults to both legs, and its two-GPU leg selects that test by name (`-k isolates_two_cuda_devices`). Only a revision with neither defaults to one GPU. An explicit list must contain distinct positive integers, and counts above one require the marker or a test of that name at the selected revision. Set `nb_devices` to `[1]` to run only the full suite. The selected revision supplies its own runner and Modal client pin, so manual dispatch can test `6db5bdd` and later revisions: older ones lack the `modal` dependency group, or `.modal/` altogether, and fail the check step before any Modal call. The zero-pass gate belongs to the revision's own runner, so a revision from before `0.3.0` can pass with every selected test skipped. The default two-GPU request is `L4:2`, with `A10:2` and `L40S:2` as fallbacks. A custom accelerator uses that type with the selected device count.

The `run-gpu-benchmarks` label and manual preset `all` both run `rfdetr` and `wide` in parallel. A named preset runs by itself. The lane fails if any case misses exact parity, any case is incomplete, or the public call uses a backend other than Triton. The workflow posts medians across process rounds and a list of unmeasured cases in the run summary and, for a label run, as a pull request comment. When space runs out, the reports shorten the diagnostics or point to the artifacts. The uploaded `gpu-benchmark-<preset>` JSONL artifacts hold the complete records. The private Triton lane runs all four validation modes to measure validation overhead. `rfdetr` and `wide` default to three fresh-process rounds. Pass `--process-rounds 1` on dispatch for a shorter run. A dispatch runs the selected revision's own runner and benchmark script, `.modal/test_runner.py` before the runner was renamed, so it can benchmark `881e5c3` and later revisions. `readme` needs `ed522be` or later and `ab` needs `4770c35` or later; the check step rejects an older revision before any Modal call.

For a kernel speedup claim, run the same workloads against both the baseline and candidate installed from their exact revisions on the same GPU and software stack. Use `make benchmark-rfdetr BENCHMARK_ARGS="--output baseline-rfdetr.jsonl"` for the matcher. For batch-208 large shapes, run `make benchmark BENCHMARK_ARGS="--batches 208 --dtypes float32 --backends scipy,public_cuda,triton --workers 300 --tasks 300,600 --output baseline-large-300.jsonl"` and, separately, `make benchmark BENCHMARK_ARGS="--batches 208 --dtypes float32 --backends scipy,public_cuda,triton --workers 512 --tasks 512 --output baseline-large-512.jsonl"`. Use different output paths for the candidate revision. Match the seed, warmup, repetitions and process rounds, and retain the JSONL with exact parity and input digests. Compare warm medians for the same backend, validation mode and shape across revisions. The displayed speedup column uses the current run's SciPy CPU time. Set a matcher regression tolerance before comparing the samples.

In GitHub Actions, run `readme` by choosing it explicitly on `dispatch_gpu-benchmarks.yml` and setting `gpu` to the desired model, such as `H100`. You can also run it directly on Modal with `MODAL_GPU=H100 modal run .modal/runner.py --benchmark-preset readme`. Both paths and `make benchmark-readme` use the three batch-208 shapes (`300 x 100`, `300 x 300`, `300 x 600`) with five fresh-process rounds, three warmup calls and thirty repetitions by default.

To compare two revisions on one GPU, choose `ab` on `dispatch_gpu-benchmarks.yml`, set `ref` to a pushed candidate, and set `reference` to a full commit SHA. The candidate supplies the comparison script, and each revision runs its own benchmark script. For a candidate from `0.3.0` on, a reference must contain the Python package under `src/` and a benchmark CLI that has `--preset`; `881e5c3d6caa1f18853c6b5dbbe89a41ff949199` is the first such revision, and v0.1.0 (`ecce3fd`, no `--preset` option) fails the comparison. The `solver validation` measurement-scope label that revisions before `9a0ea8a` write is translated to the current in-kernel and checked-mode labels, so it no longer rejects a reference; an older candidate applies its own, stricter checks. A reference before `19477d9` has a three-shape `wide` preset, so a comparison that includes `wide` ends `INCOMPLETE`; pass `--presets rfdetr` to compare it. To time an older release's solver on both presets, commit its `src/` on top of the current benchmark harness on a throwaway branch and pass that commit as the reference.

Run the same preset locally with `modal run .modal/runner.py --benchmark-preset ab --ab-reference <commit> --benchmark-args="--gain-threshold 0.90 --median-guard 1.02 --guard 1.10"`. In the Actions `benchmark_args` field, enter `--gain-threshold 0.90 --median-guard 1.02 --guard 1.10` without surrounding quotes. The default comparison measures both revisions and repeats the reference for three fresh-process rounds per preset. It checks matching input digests and timing settings per shape. The RF-DETR gain is one minus the median ratio and must exceed the median absolute per-shape reference drift. The default median ratio limit is `0.90`. A preset that need not gain, `wide` by default, must keep its median matched ratio at most `1.02` (`--median-guard`) and its worst one at most `1.10` (`--guard`), and every shape must be covered to pass. Partial coverage is diagnostic. The run can take up to a few hours.

Use `--gain-presets wide` to require a gain on large shapes, pair it with `--presets wide` to run only that workload, or use `--gain-presets rfdetr,wide` to require gains on both workloads. Each selected preset must be in `--presets` and pass the median ratio and reference drift checks, while all other presets use `--median-guard` on their median ratio and `--guard` on their worst ratio.

The lane saves `benchmark-ab.jsonl` and `benchmark-ab.txt`. A performance verdict of `FAIL` preserves a successful run. An `INCOMPLETE` comparison (a preset without full shape coverage) writes both tables and then fails the run with exit code 3. Invalid measurements or failed subprocesses fail the run, and the JSONL retains any records already produced.

Each fresh process starts with an empty Triton cache, so its first call includes kernel compilation. For single-revision presets, add `--cold-cache populated` to the benchmark arguments (on dispatch, in `benchmark_args`) to measure the first call of a fresh process whose cache already holds the compiled kernels instead: for every Triton case a throwaway process compiles into the cache directory first, and the measured process then starts fresh and loads the kernels from disk. Compare runs on the same GPU and software stack with matching workloads, validation modes, and round settings. The difference estimates how cache state affects full first-call latency, including cache I/O and synchronized solver execution. For these presets, the Modal runner accepts `--cold-cache` beside `--process-rounds`, `--warmup`, `--repetitions` and `--worker-timeout-seconds`.

Publish these results separately from the historical README table. Use **Fresh-process cold median (empty cache)** and **Fresh-process first-call median (populated cache)** for the two first-call results, and **Warm median** for the warm result. The console and CI tables identify each measured Triton row in the **Triton cache** column. The historical `first, shared` rows (earlier marked `first*`) describe first calls within a shared benchmark process, not a fresh-process figure. For public API timings, use the `public_cuda/triton` lane with full validation. Cite the tested revision and source-bound JSONL records, including the GPU and SciPy host CPU model. Compare SciPy times across runs only when the host CPUs match. The historical table lacks CPU model metadata.

Both label lanes trigger on `pull_request` and never on `pull_request_target`. GitHub withholds secrets from fork pull requests, so fork code cannot reach the Modal credentials even if the label is applied by mistake.

## Cost

The test lane asks for L4 and accepts A10 or L40S when L4 is unavailable. Modal's pricing page lists L4, A10 and L40S at $0.000222, $0.000306 and $0.000542 per second, about $0.80, $1.10 and $1.95 per hour. The benchmark lane defaults to L4 and requests only the selected GPU type, with no fallback, so each run measures the intended device. Modal's free tier covers $30 of compute per month. This suite runs in a few minutes, so an L4 run of a few minutes costs a few cents (at $0.000222 per second, $0.01 buys about 45 seconds) and the free tier absorbs far more runs than this project produces. Cold runs also pay a one-time image build. The image installs the dependency groups from `pyproject.toml` alone in its own layer, ahead of the source copy, so a source-only change reuses that layer and rebuilds only the checkout install, and a change to the dependency pins rebuilds all of it.
