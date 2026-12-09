# Modal GPU test lane

Hosted GitHub runners have no GPU, so the compiled Triton tests never execute in `ci_cpu-tests.yml`. This directory runs them on real NVIDIA hardware through [Modal](https://modal.com)'s serverless GPUs, following the pattern published in [Borda/affordable-GPU-CI](https://github.com/Borda/affordable-GPU-CI).

## Why it is fail-closed

Every test in `tests/unittests/test_triton.py` and `tests/integrations/test_rfdetr_gpu.py` skips itself when the host cannot honestly run a compiled kernel, and the CUDA tests in `tests/unittests/test_assignment.py` do the same. A GPU run that quietly skipped everything would report success while proving nothing, so `runner.py` checks eligibility before pytest starts and exits nonzero when the host does not qualify:

- an available CUDA device on a CUDA-enabled PyTorch build,
- PyTorch 2.4 or newer,
- the `triton` package,
- at least `--min-devices` devices with compute capability 8.0 or newer. CI sets it to the leg's device count.

A run in which pytest exits cleanly but no selected test passed also fails, with exit code 5 and a `NO TEST PASSED` line in the log. The project sets `xfail_strict = true`, so a test marked `xfail` that passes anyway fails the run instead of counting as a pass. The runner also writes the totals line from pytest's JUnit report to `test-outputs/pytest-totals.txt`, which the pull request comment shows; a leg without that file is marked as a warning. The JUnit pass count does not identify which device the test used. An expected failure (XFAIL) counts as skipped. T4 (`sm_75`) therefore fails the gate rather than passing with a fully skipped suite. Use L4, A10, L40S, A100, or H100.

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
modal run .modal/runner.py --benchmark-preset rfdetr --benchmark-args "--process-rounds 1"
```

Set `MODAL_GPU` to a single GPU type, optionally with a test device count such as `L4:2`. Tests default to `L4` with `A10` and `L40S` as fallbacks at the same device count. Benchmarks use one device of the selected type and ignore the count suffix. The image defaults to Python 3.12, which local runs can override with `MODAL_PYTHON_VERSION`.

The container installs the pinned `develop` and `rfdetr` dependency groups with CUDA PyTorch and torchvision wheels. The image build runs `make check-rfdetr` to verify the checkout is the imported copy, the RF-DETR matcher imports and the RF-DETR version matches the pin. Set `MODAL_IMAGE_BUILDER_VERSION=2025.06` on a fresh Modal workspace to avoid package installation errors on the older Debian 11 builder. Hosted CI sets the same pin. The default `tests/` path runs both `tests/unittests` and `tests/integrations`. The pytest log is mirrored to `test-outputs/pytest-output.log` next to the checkout. A benchmark run saves its records to `test-outputs/benchmark-<preset>.jsonl` and its table, when available, to `test-outputs/benchmark-<preset>.txt`.

## CI use

| Workflow                                        | Role                                                                                                                 |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `.github/workflows/_modal-gpu-tests.yml`        | Reusable test lane called by test dispatch and the label workflow                                                    |
| `.github/workflows/_modal-gpu-benchmarks.yml`   | Reusable benchmark lane called by benchmark dispatch and the label workflow                                          |
| `.github/workflows/dispatch_gpu-tests.yml`      | Pushes to `main` and `develop`, plus manual dispatch with a GPU choice and a list of device counts                   |
| `.github/workflows/dispatch_gpu-benchmarks.yml` | Manual dispatch with a GPU choice, preset and arguments                                                              |
| `.github/workflows/trigger-gpu-labels.yml`      | Runs the lane selected by `run-gpu-tests` or `run-gpu-benchmarks` on a pull request and removes that label afterward |

Set the repository secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. Both hosted lanes set `MODAL_ENVIRONMENT=develop`, so create that environment once in the Modal workspace with `modal environment create develop`. Create both trigger labels in the repository. The label workflow attempts cleanup even if revision resolution or reporting fails. Resolver failures are visible in the Actions run.

The test workflow runs one leg per device count. Leave `nb_devices` blank to run the whole suite on one GPU and tests marked `multi_device` on two GPUs. Set it to `[1]` to run only the full suite. The default two-GPU request is `L4:2`, with `A10:2` and `L40S:2` as fallbacks.

Both lanes use the selected revision's `.modal/runner.py` and `modal` dependency group. Releases from v0.2.0 include these and the `multi_device` marker. The selected revision must also define the benchmark preset you request. Test results depend on that revision's runner. For example, v0.2.0 predates the zero-pass gate, and v0.3.0 predates the totals artifact used by the current reporter.

The `run-gpu-benchmarks` label and manual preset `all` both run `rfdetr` and `wide` in parallel. A named preset runs by itself. The lane fails if any case misses exact parity, any case is incomplete, or the public call uses a backend other than Triton. The workflow posts medians across process rounds and a list of unmeasured cases in the run summary and, for a label run, as a pull request comment. Both list up to 20 unmeasured records per preset with shortened diagnostics, and cut long tables or point to the artifacts. The uploaded `gpu-benchmark-<preset>` JSONL artifacts hold the complete records. The private Triton lane runs with validation `full` and `off`. `rfdetr` and `wide` default to three fresh-process rounds. Pass `--process-rounds 1` on dispatch for a shorter run.

For a kernel speedup claim, run the same workloads against both the baseline and candidate installed from their exact revisions on the same GPU and software stack. Use `make benchmark BENCHMARK_ARGS="--preset rfdetr --backends scipy,public_cuda,triton --dtypes float32 --output baseline-rfdetr.jsonl"` for the matcher. For large and square shapes, run `make benchmark BENCHMARK_ARGS="--preset wide --backends scipy,public_cuda,triton --dtypes float32 --output baseline-wide.jsonl"`. Use different output paths for the candidate revision. Match the warmup, repetitions and process rounds, and retain the JSONL with exact parity and input digests. Compare warm medians for the same backend, validation mode and shape across revisions. The displayed speedup column uses the current run's SciPy CPU time. Set a matcher regression tolerance before comparing the samples.

In GitHub Actions, run `readme` by choosing it explicitly on `dispatch_gpu-benchmarks.yml` and setting `gpu` to the desired model, such as `H100`. You can also run it directly on Modal with `MODAL_GPU=H100 modal run .modal/runner.py --benchmark-preset readme`. Both paths use the three batch-208 shapes (`300 x 100`, `300 x 300`, `300 x 600`) with five fresh-process rounds, three warmup calls and thirty repetitions by default. Locally, run the same workload with `make benchmark BENCHMARK_ARGS="--preset readme --backends scipy,public_cuda,triton --dtypes float32 --process-rounds 5 --warmup 3 --repetitions 30"`.

To compare two revisions on one GPU, choose `ab` on `dispatch_gpu-benchmarks.yml`, set `ref` to a pushed candidate, and set `reference` to a full commit SHA. The candidate supplies the comparison script, and by default each revision runs its own benchmark script. A reference must be v0.3.0 or newer; older references are not supported. The v0.3.0 benchmark script imports `tqdm`, which is no longer a declared dependency, so time v0.3.0 the same way as an older release. To time an older release's solver, commit its `src/` on top of the current benchmark harness on a throwaway branch and pass that commit as the reference. To compare `batch_linear_assignment_indices`, pass `--call indices` in `--benchmark-args` locally or in the Actions `benchmark_args` field, with `--validate off` to skip host validation readback and error reporting. This lane runs the checked-out benchmark script against every revision and refuses revisions that lack the function.

Run the same preset locally with `modal run .modal/runner.py --benchmark-preset ab --ab-reference <commit> --benchmark-args="--gain-threshold 0.90 --median-guard 1.02 --guard 1.10"`. In the Actions `benchmark_args` field, enter `--gain-threshold 0.90 --median-guard 1.02 --guard 1.10` without surrounding quotes. The default comparison measures both revisions and repeats the reference for three fresh-process rounds per preset. It checks matching input digests and timing settings per shape. The RF-DETR gain is one minus the median ratio and must exceed the median absolute per-shape reference drift. The default median ratio limit is `0.90`. A preset that need not gain, `wide` by default, must keep its median matched ratio at most `1.02` (`--median-guard`) and its worst one at most `1.10` (`--guard`), and every shape must be covered to pass. Partial coverage is diagnostic. The run can take up to a few hours.

Use `--gain-presets wide` to require a gain on large shapes, pair it with `--presets wide` to run only that workload, or use `--gain-presets rfdetr,wide` to require gains on both workloads. Each selected preset must be in `--presets` and pass the median ratio and reference drift checks, while all other presets use `--median-guard` on their median ratio and `--guard` on their worst ratio.

The lane saves `benchmark-ab.jsonl` and `benchmark-ab.txt`. A performance verdict of `FAIL` preserves a successful run. An `INCOMPLETE` comparison (a preset without full shape coverage) writes both tables and then fails the run with exit code 3. Invalid measurements or failed subprocesses fail the run, and the JSONL retains any records already produced.

Each fresh process starts with an empty Triton cache, so its first call includes kernel compilation. For single-revision presets, the Modal runner accepts `--process-rounds`, `--warmup`, `--repetitions` and `--worker-timeout-seconds` in the benchmark arguments.

Publish these results separately from the historical README table. Use **Fresh-process cold median (empty cache)** for the first-call result and **Warm median** for the warm result. The historical `first, shared` rows (earlier marked `first*`) describe first calls within a shared benchmark process, not a fresh-process figure. For public API timings, use the `public_cuda/triton` lane with full validation. Cite the tested revision and source-bound JSONL records, including the GPU and SciPy host CPU model. Compare SciPy times across runs only when the host CPUs match. The historical table lacks CPU model metadata.

Both label lanes trigger on `pull_request` and never on `pull_request_target`. GitHub withholds secrets from fork pull requests, so fork code cannot reach the Modal credentials even if the label is applied by mistake.

## Cost

The test lane asks for L4 and accepts A10 or L40S when L4 is unavailable. Modal's pricing page lists L4, A10 and L40S at $0.000222, $0.000306 and $0.000542 per second, about $0.80, $1.10 and $1.95 per hour. The benchmark lane defaults to L4 and requests only the selected GPU type, with no fallback, so each run measures the intended device. Modal's free tier covers $30 of compute per month. This suite runs in a few minutes, so an L4 run of a few minutes costs a few cents (at $0.000222 per second, $0.01 buys about 45 seconds) and the free tier absorbs far more runs than this project produces. Cold runs also pay a one-time image build. The image installs the dependency groups from `pyproject.toml` alone in its own layer, ahead of the source copy, so a source-only change reuses that layer and rebuilds only the checkout install, and a change to the dependency pins rebuilds all of it.
