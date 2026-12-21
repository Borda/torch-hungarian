# Changelog

## Unreleased

### Added

- Add `uses_triton(shape, device)`, which tells a caller whether a cost of that shape would be solved by the Triton kernel, without solving it or warning about the fallback.

## v0.4.0 - 2026-12-10

### Changed

- Make GPU calls faster:
  - Cache the Triton eligibility check per CUDA device, so a call no longer repeats the platform, version and capability checks. The median warm time at RF-DETR shapes is 0.91 on L4, 0.91 on A100 and 0.89 on H100 of the v0.3.0 time. Timing on the A100 drifted during the session, and against its closing v0.3.0 repeat the A100 ratio is 0.93. ([#29](https://github.com/Borda/torch-hungarian/pull/29))
  - Run the Triton row pre-pass as a runtime loop at every size, so the first-call compile time no longer grows with the smaller side of the cost matrix. At 60 rows the first call fell from 8.3 s to 2.7 s on L4, 6.5 s to 2.1 s on A100 and 4.0 s to 1.2 s on H100. Costs whose smaller side is above 64 already used the loop and compile as before. ([#27](https://github.com/Borda/torch-hungarian/pull/27))
- Simplify the hosted GPU runs and their reports:
  - Write one GPU benchmark report for both the run summary and the pull request comment, with up to 20 unmeasured records per preset and the full records in the preset's artifact. Backticks in captured text are replaced, and a record with a blank status shows as `unknown`.
  - Write the backend name of an unmeasured GPU benchmark record as a code span in the pull request comment and the run summary, so a name such as `_foo_` is not rendered as italics.
  - Take the totals in the GPU test comment only from pytest's JUnit report. The Modal runner writes them to `test-outputs/pytest-totals.txt` and the test workflow uploads that file with the log. A leg without the file is reported as a warning instead of reading a totals line from the log text, which a test could print.
  - Offer a fixed list of GPU choices on test dispatch. The default runs the full suite on one GPU and the `multi_device` tests on two.
  - Use one device without fallbacks for all Modal benchmarks. A `MODAL_GPU` count suffix is ignored for benchmarks.
  - Set `xfail_strict = true`, so a test marked `xfail` that passes fails the run instead of counting as a pass in the Modal test lane.
- Simplify other repository tooling:
  - Accept same-session A/B references from v0.3.0 on only, print a pass header in place of the running case count, and print verdict ratios and limits with four decimals.
  - Rewrite relative README `src`/`href` values and inline links at build time with a short regular expression instead of a partial Markdown model. Reference-style links are no longer rewritten, and link-like text in code blocks is no longer skipped.

### Added

- Extend the same-session A/B benchmark:
  - Add `--call indices` to the same-session A/B benchmark to compare `batch_linear_assignment_indices` across revisions with full validation or `--validate off`.
  - Add `--gain-presets=none` to the same-session A/B benchmark, so a preset can be run guard-only: no preset must show a gain and each is checked against the median and slowest-shape guards.
- Add a pre-commit hook that fails when the README Colab cell pinning `--expect-package-version` for the Triton implementation differs from `__version__`.

### Removed

- Remove benchmark features:
  - Remove the benchmark options `--seed`, `--backend-order`, `--workers`, `--tasks`, `--batches`, `--cold-cache` and `--count-cases`, and the `scipy_fallback` value of `--expect-implementation`.
  - Remove `make benchmark-evidence`, `benchmark-rfdetr`, `benchmark-wide` and `benchmark-readme`. Pass the preset to `make benchmark` through `BENCHMARK_ARGS` instead.
  - Remove the `nonfinite_only` and `infeasibility_flag_only` validation modes from the benchmark and the private Triton backend.
  - Drop memory, exclusion, validation-overhead and speedup fields from benchmark JSONL records, and objective values and the first mismatch from parity diagnostics.
- Remove hosted GPU CI features:
  - Remove the count of commits the pull request head is ahead of the tested commit from the GPU reports, which still link the tested commit.
  - Remove hosted GPU compatibility checks and shims for old revisions. GPU lanes use the selected revision's `.modal/runner.py`.
  - Remove resolver-failure pull request comments. The failure stays visible in Actions, and the label workflow still attempts cleanup.
  - Remove the reusable GPU test workflow's Python version, test path and pytest argument inputs.
  - Remove `MODAL_GPU_FALLBACKS` and comma-separated `MODAL_GPU` requests. L4 tests keep the built-in A10 and L40S fallbacks.
- Drop the unused `tqdm` test dependency and the private `ValidationMode` alias, which repeated `ValidateMode`. The v0.3.0 benchmark script imports `tqdm`, so a same-session A/B against v0.3.0 needs its `src/` committed on the current benchmark harness.
- Remove `make validate-cpu` (use `make test`) and the CPU benchmark artifact upload. `make validate-gpu-multi` selects its tests by the `multi_device` marker.

## v0.3.0 - 2026-12-06

### Changed

- Make each Triton search step pick the next column with fewer cross-lane reductions, so the GPU solve of large problems is faster. ([#19](https://github.com/Borda/torch-hungarian/pull/19))
- Gate a same-session A/B preset that need not gain on both its median ratio (`--median-guard`, default `1.02`) and its slowest shape (`--guard`, default raised from `1.03` to `1.10`). ([#18](https://github.com/Borda/torch-hungarian/pull/18))
- Show one running case count across the same-session A/B benchmark; the candidate's benchmark must report its workload size with `--count-cases`. ([#17](https://github.com/Borda/torch-hungarian/pull/17))
- Let the same-session A/B benchmark require a gain on either or both workloads with `--gain-presets`, defaulting to `rfdetr`. ([#16](https://github.com/Borda/torch-hungarian/pull/16))
- Rework how the hosted GPU lanes check and report their runs ([#15](https://github.com/Borda/torch-hungarian/pull/15), [#20](https://github.com/Borda/torch-hungarian/pull/20)):
  - Accept only a bare GPU type in the `gpu` input, so `L4:2` is rejected and the device count comes from `nb_devices`. Manual benchmark dispatch checks that the selected revision defines the chosen preset before starting Modal, and manual test dispatch checks that it has a Modal runner and a `modal` dependency group before installing the client.
  - Select the two-GPU isolation tests by name on a revision that predates the `multi_device` marker. When the resolver step fails, remove the label instead of leaving it in place, then comment on the pull request and say whether the label was removed.
  - Mark the pull request comments with an outcome marker (✅ success, ❌ failure, 🚫 cancelled, ⏭️ skipped, ❔ unknown), and give a heading for any outcome but success its name in words.
  - Match pytest's final totals line for the test comment, so a diagnostic such as `2 failed in 0.10s` in a log is not mistaken for it, and say so when a log has none. A log or table that contains a Markdown fence no longer breaks the comment.
  - List the unmeasured benchmark records in the run summary, every one while they fit its size limit, and keep the pull request comment to the table and up to 20 records per preset, with the rest in the uploaded JSONL and in the run summary, which lists every record while they fit and up to 100 per preset when even clipped records do not fit. Report a preset whose results or results table are missing, or whose JSONL holds no measured record, as ⚠️ rather than green, and list the unmeasured records the JSONL holds even when the table is missing. Report a test leg whose pytest log is missing, blank or without a totals line, or whose totals record no passed test, the same way.
  - When the benchmark resolver step fails on a pull request, remove the label and comment, saying whether the label was removed.
  - Save no benchmark table when a Modal run prints none or fails the GPU gate, remove a table an earlier local run left, and have the report treat the no-table placeholder an older runner saved as a missing table.
- Make `make install-rfdetr` refuse to run on a platform other than Linux unless `RFDETR_ANY_PLATFORM=1` is set, and install nothing in that case. Make `make validate-gpu` say that it is a local run and name the hosted Modal triggers. ([#15](https://github.com/Borda/torch-hungarian/pull/15))
- Rewrite reference-style link definitions in `.github/scripts/readme_absolute_urls.py` like inline links, and leave fenced code, indented code and inline code spans alone where its partial Markdown model recognises them; the script's docstring gives known exceptions. ([#20](https://github.com/Borda/torch-hungarian/pull/20))
- Fail the Modal test lane with pytest's no-tests code 5 when the run exits cleanly but no selected test passed, such as a CUDA-only selection that skips on the host. The log ends with `NO TEST PASSED` and the reason. Refuse a comma-separated `MODAL_GPU`, or a device count above one such as `L4:2`, for benchmark and `ab` runs, which measure one device, and start their saved tables with `GPU: <device used> (requested <request>)`. ([#15](https://github.com/Borda/torch-hungarian/pull/15))
- Require `--gain-presets wide` on a same-session A/B run that selects only `wide`. `--presets wide` alone, which v0.2.0 accepted as a slowdown check, now exits with a usage error, and naming `wide` in `--gain-presets` makes it require a gain. ([#16](https://github.com/Borda/torch-hungarian/pull/16))
- Run both hosted Modal GPU workflows in the Modal environment `develop` instead of `torch-hungarian`, so the Modal workspace needs an environment of that name. ([#16](https://github.com/Borda/torch-hungarian/pull/16))
- Add README tables comparing warm latency across versions on L4, A100 and H100. ([#19](https://github.com/Borda/torch-hungarian/pull/19))
- Add opt-in compiled tie tests at 32,767 and 32,768 columns, enabled with `TORCH_LINEAR_ASSIGNMENT_WIDE_KERNEL_TESTS=1`. ([#19](https://github.com/Borda/torch-hungarian/pull/19))
- Stop the animations in the README illustrations for readers who prefer reduced motion. ([#15](https://github.com/Borda/torch-hungarian/pull/15))
- Document `MODAL_IMAGE_BUILDER_VERSION=2025.06` for a fresh Modal workspace. ([#15](https://github.com/Borda/torch-hungarian/pull/15))

### Fixed

- Correct the README description of the algorithm: prices start at zero, reduced costs can start negative, and the certificate states that no reduced cost is negative at the end. ([#15](https://github.com/Borda/torch-hungarian/pull/15))
- Correct the Modal guide on which revisions the manual dispatches and the A/B reference accept and which older revisions default to two device legs. Document the `modal environment create develop` setup step and that a non-strict XPASS counts as a passed test. ([#15](https://github.com/Borda/torch-hungarian/pull/15), [#20](https://github.com/Borda/torch-hungarian/pull/20))
- Return the result for a cost with no problems, no workers or no tasks without a host solve. `batch_linear_assignment` and `batch_linear_assignment_indices` used to make one SciPy call per problem, and the indices call built the full `(B, W)` assignment first, so a large `(B, W, 0)` input could exhaust memory. The result is built on the input's device, and an empty cost on a device that cannot copy to the host, such as `meta`, now returns instead of raising. ([#15](https://github.com/Borda/torch-hungarian/pull/15))
- Close gaps in the benchmark harness and the A/B comparison ([#15](https://github.com/Borda/torch-hungarian/pull/15), [#20](https://github.com/Borda/torch-hungarian/pull/20)):
  - Exit nonzero on an exact-parity failure even with `--allow-incomplete`, which now waives only incomplete measurements.
  - Withhold the CPU/GPU speedup when the rows are not comparable: the public call ran SciPy, the two lanes solved different inputs, or a round did not complete. The table cell shows `withheld` with the reason listed below it, and JSONL records carry `speedup_withheld` instead of `speedup_vs_scipy_cpu`. A row shows exact parity only when every round completed.
  - Label batches that the public call solves with SciPy on purpose, while Triton could run, as `scipy_host_routed` instead of `scipy_fallback`. `--expect-implementation triton` accepts them, so `make benchmark BENCHMARK_ARGS="--batches 1"` works on a supported GPU. Such rows are never acceptance evidence.
  - Free each launch's workspace before the next one in the CUDA-event timing, which kept two workspaces alive.
  - Accept a reference revision from before v0.2.0 in the A/B comparison, which wrote a different measurement-scope label and was always rejected. Reject a record whose warm-median aggregate contradicts its per-round medians, and reject `--presets` names other than `rfdetr` and `wide`. An `INCOMPLETE` comparison now writes its tables and then exits with code 3, so the Modal lane fails instead of passing without a verdict; a `FAIL` verdict still exits 0. A candidate that measures none of the reference's shapes now ends the same way instead of stopping the run with an error.
  - Count a historical revision's tqdm progress bar in the same-session A/B benchmark's running case count.
  - Reject a NaN, infinite or non-positive `--gain-threshold`, `--median-guard` or `--guard`, and a `--process-rounds` below 1, with a usage error in the A/B benchmark. Print a custom limit in full, so `--median-guard 1.025` no longer reads as `1.02`, print a measured ratio, gain or drift with more decimals when rounding would make it read against the verdict, and name the `--gain-presets` value to pass when it falls outside `--presets`.
- Close gaps in the GPU run reports ([#15](https://github.com/Borda/torch-hungarian/pull/15), [#20](https://github.com/Borda/torch-hungarian/pull/20)):
  - Report a benchmark preset whose JSONL records are missing or empty as a warning, even when its results table is present.
  - Read a benchmark JSONL line that is not an object with a string `status`, such as `null`, as an unparsable record instead of failing the report. A record's backend, shape or diagnostic is left out when it is not in the expected form.
  - Size the reports in UTF-8 bytes and cut tables and logs between characters, so a table of wide characters no longer drops the limitations from the run summary. When even records with a clipped status and diagnostic do not fit, the run summary lists up to 100 unmeasured records per preset. The pull request comment says the run summary lists every record only when it does, and does not send readers there when it lists none.
  - Read ruled test totals only from a log that holds a pytest session header and bare totals only from one that holds none, show none that a fatal interpreter error follows, and keep a quiet run's totals when an interpreter shutdown notice follows them. A test that prints its own session header and totals in a quiet run, as a `pytester` test does, can still put those in the comment.
- Make `.github/scripts/readme_absolute_urls.py` read blockquotes, `<path>` destinations, destinations on the next line and parentheses in paths, count a reference definition only where Markdown starts one, and leave HTML comments alone. A paragraph line that only looks like a definition no longer fails the build. A destination with percent escapes or `..` segments is checked and rewritten as the file it names, and one that leaves the checkout, through a symlink too, aborts the run. An inline link counts only when it is complete through its closing parenthesis, and `<!--` in a link title or after a backslash reads as text. ([#20](https://github.com/Borda/torch-hungarian/pull/20))

## v0.2.0 - 2026-12-02

### Added

- Add `batch_linear_assignment_indices(cost, *, validate="full")`, which returns SciPy's `(row_ind, col_ind)` as `torch.long` tensors of shape `(B, min(W, T))` on the input's device:
  - On Triton, pair conversion adds no host reads. Full validation reads back once after the launch to check for NaN, `-inf` and infeasibility.
  - For calls routed to Triton, `validate="off"` skips host flag readback and error reporting and allows CUDA graph capture after a side-stream warm-up. Invalid or infeasible costs then return unspecified indices. SciPy-backed paths always validate.
  - The README includes a CUDA graph example.
- Add RF-DETR integration coverage and an example:
  - Test the RF-DETR integration against RF-DETR's own SciPy matcher. `tests/integrations/test_rfdetr.py` compares RF-DETR v1.12.1's batched solve with its per-problem SciPy oracle at training shapes: 300 queries in 13 groups, 0 to 30 targets per image, several decoder layers, more targets than queries per group, and mixed query counts. Continuous costs must return the oracle's exact index pairs, and tied costs its objective. `tests/integrations/test_rfdetr_gpu.py` repeats the comparison on the Triton kernel and checks RF-DETR's CUDA matcher, single- and multi-layer, against the host matcher; each nonempty test overrides the small-batch routing rule and asserts that the kernel ran, so an unsupported GPU cannot turn it into SciPy against SciPy. The all-empty case has nothing to launch and skips that assertion.
  - Add an `rfdetr` dependency group and `make install-rfdetr`, which installs the checkout after RF-DETR with `--no-deps` and fails unless the package is imported from the checkout. RF-DETR's `train` extra pins an older `torch-hungarian` and is not used. A separate CPU workflow job runs the host tests, and the Modal GPU image installs the group and checks the import origin at build time.
  - Add `examples/rfdetr_integration.ipynb`, a GPU notebook for RF-DETR's solve. It runs RF-DETR v1.12.1's current `_solve_to_indices` next to the replacement built on `batch_linear_assignment_indices`, asserts both return identical `(rows, cols)`, times both at 52, 208 and 624 problems, and ends with an A/B run of the `rfdetr` benchmark preset at an identified post-release baseline and one pinned candidate on the same GPU, flagging shapes from the unrounded slowdown ratio.
- Extend the benchmark harness:
  - Add `--preset rfdetr` and `--preset wide` to the benchmark, with `make benchmark-rfdetr`, `make benchmark-wide`, and `modal run .modal/runner.py --benchmark-preset <name>`. A preset is a list of explicit `(batch, workers, tasks)` shapes, so one run can mix worker counts. Every Triton row also reports solver time from CUDA events. The window includes workspace initialization and in-kernel validation. It excludes dtype promotion, transpose, wrapper-side checks, host readback, error reporting, and result conversion.
  - Add a `readme` benchmark preset with the three batch-208 shapes of the README performance table, `make benchmark-readme`, and an explicit `readme` choice on `dispatch_gpu-benchmarks.yml`. `make benchmark-readme` and the Modal runner run five fresh-process rounds, three warmup calls and thirty repetitions by default; the bare `--preset readme` CLI defaults to three rounds and ten repetitions. It produces source-bound JSONL for separately labeled cold and warm measurements. In GitHub Actions, `all` and the `run-gpu-benchmarks` label still run `rfdetr` and `wide`. The benchmark workflow now removes its trigger label by the current name `run-gpu-benchmarks`.
  - Add `--cold-cache populated` to the benchmark, with `empty` (the default) keeping every fresh worker on an empty Triton cache. With `populated`, a throwaway worker compiles each Triton case into the cache directory and the measured fresh worker then finds the kernels on disk, so matched runs can estimate the effect of cache state on full first-call latency. Aggregated records and summary tables identify the cache mode. Failed priming records stop measurement and preserve the worker failure details. The Modal runner accepts the option and the dispatch workflows document it.
  - Add an `ab` benchmark preset that compares a candidate commit with a reference commit in one Modal container, with a repeat of the reference to show the drift. `benchmarks/revision_ab.py` runs the `rfdetr` and `wide` presets for each revision, rejects any record that is not an exact, clean, isolated measurement of its revision, and prints per-shape median ratios of the public call with a verdict: a median ratio of at most 0.90 on `rfdetr` with a fractional gain above the median absolute per-shape drift, and full `wide` shape coverage with no ratio above 1.03. Each preset must cover its whole workload, or the verdict is `INCOMPLETE`. Run it with `modal run .modal/runner.py --benchmark-preset ab --ab-reference <commit>` or choose `ab` and a `reference` on `dispatch_gpu-benchmarks.yml`.
  - Move the benchmark script to `benchmarks/benchmark.py` and its tests to `benchmarks/_tests/`. Direct `python tests/benchmark.py` calls and test paths need the new location; `make benchmark` and `make test` already use it. The `ab` comparison accepts extra intermediate candidates through `--extra-candidates`, and the `wide` preset now has four shapes, the added one being `208 x 300 x 300`.
  - Skip benchmark runs that measure the Triton backend, or expect the public call to use it, on a GPU below compute capability 8.0, such as a T4. The run writes one `gpu_ineligible` record naming the device and its capability before any case starts, prints it under a new `Limitations` list, and exits nonzero unless `--allow-incomplete` is given, like the existing no-GPU skip. A `public_cuda`-only run still measures a legacy build or the SciPy fallback on such a GPU.
- Run the GPU benchmark presets on Modal through manual dispatch via `dispatch_gpu-benchmarks.yml` or the maintainer-applied `run-gpu-benchmarks` pull request label via `trigger-gpu-labels.yml`. It writes the results table and the unmeasured records (up to 20 per preset, with the rest in the uploaded JSONL) to the run summary, comments them on the pull request for the label, uploads the JSONL records, and removes the label. The Modal runner now also saves the printed table as `test-outputs/benchmark-<preset>.txt`.
- Split the suite into `tests/unittests/` for the package's own tests and `tests/integrations/` for tests against downstream projects. `make test` and the CPU matrix run the unit tests; the Modal lane runs both. The compiled-kernel host checks move to `tests/_triton_eligibility.py`, shared by both suites.

### Changed

- Make the Triton solver cheaper per call and route small batches to the host:
  - Reduce Triton host overhead for RF-DETR shapes. The kernel's row pre-pass, unrolled for up to 64 rows, checks for NaN and `-inf` and sets bit 1 of one batch-wide flag, and failed programs set bit 0 atomically. The host reads the flag once with `item()` in checked solves, so a checked call needs one host read and no separate reduction launch. An invalid entry raises before an infeasible problem, as before. The kernel initializes its workspaces in one `uint8` allocation with only the flag zeroed on the host. The indices path writes row-sorted `int64` pairs directly into independent output tensors. Within an existing specialization key (GPU, dtype, row and column counts, pointer alignment, and warps), pairs specialize on orientation and the plain solve shares the same orientation-independent variant. The author timed `daf4552` against `9763ea6` on one RTX PRO 6000 Blackwell with batches of 52, 208, and 624 problems of 300 workers by 1 to 30 tasks. Reported median latency ratios were 0.775 for checked indices through host-side pairs, 0.830 unchecked, 0.868 for the plain public solve, and 0.936 for private solve. These measurements predate the plain specialization change at `c515b6e` and the independent output buffers. The author reported compiled correctness on an L4 at `c515b6e`.
  - Launch the Triton kernel with 4 warps when the solver's column block is at least 512 and it has at least 128 rows. Other launches, including RF-DETR matcher shapes, use one warp. Barriers order cross-lane workspace accesses for every warp count, including after the `col4row` read and after each augmenting-path step. The GPU suite checks both assignment maps against SciPy across more than 100,000 problems at each of 1, 2, 4 and 8 warps, with separate coverage for float64 and forbidden edges.
  - Start each workspace section at a 16-byte-aligned offset inside the one backing allocation, so the batch size does not change the kernel's pointer-alignment specialization and does not trigger a new compile.
  - Solve small CUDA batches with SciPy on the host, without the fallback warning: one problem, two problems with `max(W, T) <= 64`, or up to four problems with `max(W, T) <= 32`. The rule assumes the host solve is faster there even with the transfers; no in-tree benchmark measures the thresholds. The result still returns on the input's device. The default benchmark batches drop 1 for the same reason, since the public call would not measure the GPU; pass `--batches 1` to keep it.
- Tidy the benchmark output:
  - Print one benchmark table row per case instead of one per process round. Warm, kernel, and cold times are medians across rounds, warm p95 is the worst round's, parity is exact only when every round was, and the speedup is recomputed from the medians; skipped and failed records still print individually, and the JSONL keeps every round.
  - Name both the lane and the implementation in the benchmark table's backend column when they differ, so the public call reads `public_cuda/triton` and no longer prints the same label as the private `triton` lane.
  - Print up to 20 benchmark progress lines per nonterminal run, with a final line after the last completed case. A terminal still redraws a live bar.
- Rework the hosted GPU lanes and their pull request reports:
  - Route the GPU label lanes through `trigger-gpu-labels.yml`, which runs only the lane named by the label: `run-gpu-tests` calls `_modal-gpu-tests.yml` and `run-gpu-benchmarks` calls the new `_modal-gpu-benchmarks.yml`. Each reusable workflow now runs and reports its own lane (the test report moved there from the label workflow), and every job name is unique across the workflows: `gpu-tests-resolve`, `gpu-tests-run`, `gpu-tests-report`, `gpu-benchmarks-resolve`, `gpu-benchmarks-run`, `gpu-benchmarks-report`, and one caller job per trigger. The CPU test jobs carry the matching `cpu-` prefix (`cpu-tests`, `cpu-tests-rfdetr`, `cpu-tests-workflow-scripts`), so test and benchmark jobs say which hardware they run on. `dispatch_gpu-benchmarks.yml` is now only the manual dispatch trigger for the benchmark workflow. One label used to start both label workflows and skip one, so a pair of labels showed four runs, two of them skipped; now each label starts one run named after the label and the pull request, with the other lane's job skipped. A label that is neither lane still starts a run in which both lane jobs skip, because GitHub cannot filter the trigger by label name.
  - Rename the GPU test label `gpu-tests` to `run-gpu-tests`, the dispatch input `min_devices` to `nb_devices`, and the Modal runner `.modal/test_runner.py` to `.modal/runner.py`. Manual benchmark dispatch now offers the fixed GPU choices `L4`, `A10`, `L40S`, `A100` and `H100` in place of free text.
  - Run Modal GPU tests once per device count against one resolved commit. When the selected revision has `multi_device` tests, the default runs the whole suite on one GPU and those tests on two GPUs. Older revisions default to one GPU, and manual dispatch can explicitly select `[1]`. The default two-device request is `L4:2`. The pull request comment reports each leg's available conclusion and log, then the workflow removes `run-gpu-tests` after posting succeeds.
  - Let the Modal test lane fall back to A10 or L40S when it asks for L4. `MODAL_GPU` stays `L4` by default, `MODAL_GPU_FALLBACKS` (default `A10,L40S` for an L4 request, none otherwise, empty to turn off) names the other types, and a device count such as `L4:2` is copied to each fallback. The benchmark lane never uses fallbacks, so its timings remain comparable. The image now installs the dependency groups from `pyproject.toml` in a layer before the source copy, so a source-only change reuses it: in five earlier runs the image build took 52 to 70 s on every commit, of which 24 to 35 s was downloading packages. An earlier run spent 26 minutes between the image build and the GPU container starting, so the wait for a GPU, not the build, is the larger cost.
  - Mark the pull request comments from the Modal runs with a green check or a red cross: the title and job result of the `gpu-tests` and `gpu-benchmarks` comments, and each benchmark preset heading, which takes its outcome from that preset's own matrix job. The benchmark report job gains `actions: read` for this, and its comment is bounded below GitHub's size limit, with the label removed even when posting fails. The report moves out of the workflow into `.github/scripts/gpu-benchmark-report.js`, which `.github/scripts/gpu-benchmark-report.test.js` covers with Node's built-in test runner in a new `cpu-tests-workflow-scripts` job of the CPU workflow.
  - Name the tested commit in the `gpu-tests` and `gpu-benchmarks` pull request comments and in the benchmark run summary, with how many commits the pull request head is ahead of it, since a run can start well after the label and the branch keeps moving. A new `.github/scripts/tested-commit.js`, with its own tests, builds the line for both workflows; the `gpu-tests-report` job loads `.github/scripts` from the workflow revision and names the separately resolved tested commit.
- Update the README and the PyPI description:
  - Make the README's relative paths absolute at release time, so the PyPI long description shows its images and links. `.github/scripts/readme_absolute_urls.py` runs in `publish-pkg.yml` before the build and rewrites each relative image to a `raw.githubusercontent.com` URL pinned to the released commit and each other relative file to a GitHub blob link, leaving anchors, absolute URLs and fenced code alone. A path that does not exist fails the build. The README keeps relative paths, which GitHub renders directly, and `tests/unittests/test_readme_absolute_urls.py` checks the script and the real README.
  - Redesign the README around a project-scope and credit note, a feature overview, three animated illustrations in `docs/assets/` (the problem, how the solver finds the matching step by step, and the CPU against the Triton kernel) and a static flowchart of how a call picks its backend, an API reference with its errors, practical notes, an integration section and a development guide with the make targets and the hosted GPU CI. The performance tables now come from one harness: L4, A100 and H100 rows from the `readme` preset (`validation=full`, five fresh-process rounds) showing the first call with the Triton kernels already on disk and the warm call, a separate cache-state first-call comparison per GPU, with the earlier shared-process measurements kept in a collapsed block under their old labels.
  - State RF-DETR's current dependency in the README and `examples/rfdetr_integration.ipynb`. Releases v1.12.0 and v1.12.1 pin `torch-hungarian==0.1.0rc0`, while RF-DETR's `develop` branch depends on the upstream `torch-linear-assignment` distribution, which provides the same import name, so only one can be installed. The example now recommends `validate="off"` for RF-DETR's call sites, because its matcher checks `torch.isfinite` on the cost before assigning.
  - Refresh the README performance and first-call tables from L4, A100 and H100 runs at commit `52e32fe`, which includes the host-overhead change but predates the restored compile-time dimensions in #14. Warm speedups over SciPy now span 35.7x to 162.2x. A populated Triton cache cuts the first call to about 0.4 s on the A100 and H100, while the L4 stays near 1.2 s.

### Fixed

- Fix device handling in the solver:
  - Solve a cost on any device other than the CPU or CUDA, such as MPS or XPU, on the host and return the assignment on the input's device. The CPU path used to call `numpy()` on the accelerator tensor and raise `TypeError`.
  - Launch the Triton solve on the cost's own GPU when it is not the current one. The launch used to go to the current device, so a cost on `cuda:1` with `cuda:0` current could fail or run on the wrong GPU; the common case, where the device is already current, opens no device context.
  - Compute the per-batch offsets in the Triton kernel in 64 bits. Batches of more than 2\*\*31 elements wrapped the 32-bit offsets and read and wrote the wrong addresses.
- Reduce large common cost offsets in the Triton search when every finite row subtraction is exact. Matrices with unsafe shifts retain the original search arithmetic, so float32 costs with large row offsets keep an assignment as good as SciPy's.
- Say which of its two conditions failed when the multi-layer RF-DETR GPU test asserts, and resolve the checkout path in the Modal import check the same way as the imported package path.

## v0.1.0 - 2026-11-21

### Added

- Add hosted GPU testing on Modal:
  - Add a hosted GPU test lane on Modal's serverless NVIDIA hardware, ported from [Borda/affordable-GPU-CI](https://github.com/Borda/affordable-GPU-CI). A reusable workflow runs `.modal/test_runner.py`, which installs the pinned `develop` dependency group into a CUDA container, with the Modal client coming from a separate `modal` dependency group, and uploads the pytest log. It is called on pushes to `main` and `develop`, through manual dispatch with a GPU and device count, and from the maintainer-applied `gpu-tests` pull request label, which also posts the result and removes itself. The label lane triggers on `pull_request` rather than `pull_request_target`, so fork code never receives the Modal credentials.
  - Fail the Modal lane closed on GPU eligibility. Every compiled Triton test skips itself on an ineligible host, so the runner checks for a CUDA-enabled PyTorch 2.4 or newer build, the `triton` package, and the requested number of devices with compute capability 8.0 or newer before pytest starts, and exits nonzero otherwise. A fully skipped suite can no longer be reported as a passing GPU run.

### Changed

- Point the README citation section at the published Neurocomputing and AAAI Conference on Artificial Intelligence versions of the HoTPP and DeTPP papers instead of the arXiv preprints.

### Fixed

- Harden cost handling:
  - Accept gradient-bearing CPU costs and unsupported-CUDA fallback costs without changing the input's autograd graph.
  - Reject complex costs consistently before backend dispatch or private Triton conversion, including empty batches and private validation modes.
- Harden the benchmark harness:
  - Bind benchmark evidence to each worker's imported dispatch source and record the benchmark checkout's dirty state even when the revision is supplied by the copied runner.
  - Bound benchmark workers to 900 seconds by default, configurable with `--worker-timeout-seconds`; record timeouts as ineligible `worker_timeout` results.

## v0.1.0rc1 - 2026-09-08

### Added

- Add a hosted packaging gate: one job builds the wheel and the source distribution and uploads them, and a second job downloads that artifact without a checkout, installs the wheel with pip, and imports the package to report its version.

### Changed

- Continue the project as a fork:
  - Continue the project as the [Borda/torch-hungarian](https://github.com/Borda/torch-hungarian) fork, published on PyPI as `torch-hungarian`. Ivan Karpukhin remains the author of the original project and of the v0.0.x compiled CUDA line; Jirka Borovec is the maintainer of this fork.
  - Keep the import name `torch_linear_assignment`, so code written against the upstream project and against `torch-hungarian==0.1.0rc0` needs no change.
  - Point the package metadata, README badges, install command, and Colab reproduction cells at the fork, and add source, changelog, and upstream project URLs.
- Recognize both distributions in the benchmark and legacy targets:
  - Resolve the installed version from `torch-hungarian` first and from `torch-linear-assignment` second in `tests/benchmark.py` and `make benchmark`, so the fork and the frozen v0.0.6 upstream baseline are both recognized.
  - Uninstall `torch-hungarian` in `make install-legacy` before installing the v0.0.6 baseline. Both distributions provide `torch_linear_assignment`, so without this the target could report the fork's version while running the legacy backend.
- Raise the PyTorch floor from `1.12.0` to `2.0.0`. The Triton path already required `2.4` at runtime, and the SciPy fallback carries the older environments no further.
- Modernize the packaging:
  - Declare all packaging metadata in `pyproject.toml` through the standard `[project]` table and delete `setup.py`. The published runtime requirements are unchanged; `Home-page` becomes a `Homepage` project URL, and the author and maintainer fields take their canonical `Name <email>` form.
  - Move the package sources under `src/`, so tests and tooling can no longer import the package from the working directory by accident.
  - Export `torch_linear_assignment.__version__` and read the distribution version from it through `[tool.setuptools.dynamic]`, so the package holds the single version declaration.
  - Fold `requirements.txt` into `[project.dependencies]` and `requirements-ci.txt` into a pinned `develop` dependency group, alongside an unpinned `test` group for local tooling. Dependency groups stay out of the published metadata, unlike extras.
- Install the hosted validation environment with `uv`, which resolves the pinned `develop` group and reports the dependency check. The Makefile keeps `pip`, because `uv` ignores user site-packages and would shadow a local user-site install.

### Removed

- Remove the legacy CUDA code:
  - Remove the legacy CUDA and C++ sources, the `TLA_BUILD_LEGACY_CUDA` opt-in build, and the in-process `legacy_cuda` benchmark backend. The v0.1.0+ public API never dispatched to that extension, nothing built or tested it, and the sources remain available upstream and in this repository's history.
  - Legacy comparisons keep working through the documented cross-environment route: `make install-legacy` installs the exact PyPI v0.0.6 baseline, and `make benchmark` still identifies, pins, and accepts a run that executes `legacy_cuda`.

### Fixed

- Restrict the `triton` runtime dependency to Linux `x86_64`, matching the marker PyTorch itself uses. Triton publishes no aarch64 wheel and no source distribution, so the previous Linux-wide marker made installation fail outright on ARM Linux instead of falling back to SciPy.
- Fix the hosted CI:
  - Pin `triton` in the hosted CI snapshot. The CPU-only PyTorch wheel omits the `triton` dependency that the CUDA wheel carries, so `pip check` failed on every matrix job.
  - Upload the CPU-only benchmark diagnostic only when the benchmark step actually ran, so a failing install no longer reports a second, misleading missing-artifact error.

## v0.1.0rc0 - 2026-08-20

### Added

- Add the Triton CUDA backend and its tests:
  - Add a lazy Triton CUDA backend for Linux NVIDIA GPUs with compute capability 8.0 or newer and Torch 2.4 or newer.
  - Add exact SciPy parity, dtype, autocast, non-finite input, non-default stream, and large-batch regression coverage for the Triton solver.
- Add benchmark evidence tooling:
  - Add reproducible author-run GPU validation and JSONL benchmark reporting with paired SciPy and legacy v0.0.6 comparisons.
  - Add a fresh-process benchmark harness: every case runs in its own interpreter with a unique empty Triton cache, retains raw cold and warm samples, and enforces exact SciPy parity on each measured call.
  - Add self-authenticating JSONL evidence that binds every record to the benchmark Git revision and source digest, the imported package origin and digest, the executed backend module digest, the input digest, the CPU model, dependency versions, and available `nvidia-smi` state.
  - Add `make benchmark-evidence` for paired `off`, `nonfinite_only`, `infeasibility_flag_only`, and `full` validation-overhead, memory, and isolated cold-compilation records across five process rounds.
- Add validation gates and hosted CI:
  - Add `make validate-gpu-multi`, a fail-closed two-GPU acceptance gate, and a compiled-backend regression test that keeps stream, current-device, and workspace state isolated across two CUDA devices.
  - Add a pinned `requirements-ci.txt` hosted validation snapshot, a Python 3.10, 3.12, and 3.13 test matrix, a CPU-only benchmark diagnostic artifact, and a pre-commit gate in hosted CI.

### Changed

- Define the package and solver behavior:
  - Ship a pure-source package by default; normal installation no longer compiles the legacy CUDA extension.
  - Require Python 3.10 or newer.
  - Preserve `float64` solver precision, promote `float16`, `bfloat16`, and integer inputs to `float32`, and match SciPy's infeasible and invalid-cost behavior.
  - Fall back to SciPy on unsupported CUDA runtimes and return the assignment to the input device.
- Tighten the benchmark and legacy-baseline tooling:
  - Make `make benchmark` fail closed by default: missing GPU or backend execution, out-of-memory, worker failure, package or implementation identity mismatch, incomplete process rounds, and parity failure all exit nonzero. `--allow-incomplete` is only for CPU-only diagnostics, and its rows remain ineligible for performance acceptance.
  - Pin `make install-legacy` to the exact PyPI v0.0.6 baseline and fail if the checkout shadows that installed distribution.
- Split the publish workflow into separate build and publish jobs, pin action digests, publish through a protected environment with trusted publishing, and verify both the wheel and the source distribution against the release tag from outside the workspace.

### Migration

- Existing `batch_linear_assignment` and `assignment_to_indices` calls do not require API changes.
- Users who require the compiled CUDA implementation, including execution on T4 (`sm_75`), should remain on the maintenance-only v0.0.x release line. Release v0.0.6 can be installed with `python -m pip install "torch-linear-assignment==0.0.6"`.
- The Triton path requires Linux, an NVIDIA GPU with compute capability 8.0 or newer, Torch 2.4 or newer, and Triton. Other supported environments continue through SciPy.

### Validation status

- Exact assignment parity and all GPU tests pass on NVIDIA L4 (`sm_89`), A100 (`sm_80`), and RTX PRO 6000 Blackwell (`sm_120`) author-run environments.
- H100 validation and isolated fresh-process cold-start measurements remain pending. Published warm timings are paired with same-machine SciPy and legacy baselines; they are not generalized across hardware.
- The published tables predate this benchmark harness and carry no JSONL provenance, so they are provisional author-run evidence. Publication-grade cold claims require a source-bound, five-process rerun on each advertised GPU class.
