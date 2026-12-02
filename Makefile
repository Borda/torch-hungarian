PYTHON ?= python
BENCHMARK_ARGS ?=
# Set to 1 to let install-rfdetr run on a platform other than Linux.
RFDETR_ANY_PLATFORM ?=

.PHONY: help install install-legacy install-dev install-rfdetr check-rfdetr test test-rfdetr benchmark benchmark-evidence benchmark-rfdetr benchmark-wide benchmark-readme validate validate-cpu validate-gpu validate-gpu-multi clean

help:
	@echo "install      editable pure-source install"
	@echo "install-legacy install and verify the exact PyPI 0.0.6 baseline"
	@echo "install-dev  install plus the test tooling"
	@echo "install-rfdetr install-dev plus rfdetr, then verify the checkout is imported;"
	@echo "             its torchvision pin installs torch 2.8.0 over the local build;"
	@echo "             Linux only unless RFDETR_ANY_PLATFORM=1 is set"
	@echo "test         run the unit tests (tests/unittests)"
	@echo "test-rfdetr  run the RF-DETR integration tests; fails if rfdetr is missing"
	@echo "benchmark    run SciPy and available GPU benchmark comparisons"
	@echo "benchmark-evidence record paired Triton validation, memory, and isolated cold evidence"
	@echo "benchmark-rfdetr RF-DETR training shapes, with validation-off solver time"
	@echo "benchmark-wide wide and square shapes, with validation-off solver time"
	@echo "benchmark-readme the batch-208 shapes of the README performance table, five process rounds"
	@echo "validate-cpu install-dev and test - runs anywhere"
	@echo "validate-gpu GPU test and metadata lane - skips cleanly without a CUDA device"
	@echo "validate-gpu-multi two-GPU compiled Triton acceptance - fails unless two eligible GPUs are visible"
	@echo "validate     correctness tests once, with GPU metadata when available"
	@echo ""
	@echo "Linting is not part of this gate; it runs through pre-commit."
	@echo "Legacy CUDA comparisons run through install-legacy in a separate environment."

install:
	$(PYTHON) -m pip install -e . --no-build-isolation

install-legacy:
	$(PYTHON) -m pip install pandas tqdm
	$(PYTHON) -m pip uninstall -y torch-hungarian
	$(PYTHON) -m pip install --no-build-isolation --no-deps --force-reinstall "torch-linear-assignment==0.0.6"
	@set -e; \
	verify_dir=$$(mktemp -d); \
	trap 'rm -rf "$$verify_dir"' EXIT; \
	cd "$$verify_dir"; \
	TLA_CHECKOUT="$(CURDIR)" $(PYTHON) -c "import importlib.metadata as m, os; from pathlib import Path; import torch_linear_assignment as package; version = m.version('torch-linear-assignment'); origin = Path(package.__file__).resolve(); checkout = Path(os.environ['TLA_CHECKOUT']).resolve(); assert version == '0.0.6', version; assert checkout not in origin.parents, f'checkout shadows legacy install: {origin}'; print(f'Legacy distribution: {version} | module: {origin}')"

# The same tooling is declared as the pyproject "test" dependency group; pip
# below 25.1 cannot install a group, so this target names the packages instead.
install-dev: install
	$(PYTHON) -m pip install pandas pytest tqdm

# rfdetr goes in first and the checkout last with --no-deps, so nothing rfdetr
# pulls in can replace the code under test. The check runs outside the checkout
# so the working tree cannot satisfy the import by accident.
# The rfdetr and torchvision pins carry no platform markers, and the torchvision
# pin replaces the local torch build, so only Linux installs them by default.
# The guard runs before install-dev, so a refused run installs nothing.
install-rfdetr:
	@system=$$(uname -s); \
	if [ "$$system" != "Linux" ] && [ "$(RFDETR_ANY_PLATFORM)" != "1" ]; then \
		echo "install-rfdetr: this platform is not Linux ($$system). The rfdetr and torchvision pins can replace the local torch build; rerun with RFDETR_ANY_PLATFORM=1 to install them anyway." >&2; \
		exit 1; \
	fi
	$(MAKE) install-dev
	$(PYTHON) -m pip install "rfdetr==1.12.1" "torchvision==0.23.0"
	$(PYTHON) -m pip install -e . --no-deps --no-build-isolation
	$(MAKE) check-rfdetr

check-rfdetr:
	@set -e; \
	verify_dir=$$(mktemp -d); \
	trap 'rm -rf "$$verify_dir"' EXIT; \
	python_path=$$(command -v $(PYTHON)); \
	python_path=$$(cd "$$(dirname "$$python_path")" && pwd)/$$(basename "$$python_path"); \
	cd "$$verify_dir"; \
	TLA_CHECKOUT="$(CURDIR)" "$$python_path" -c "import importlib.metadata as m, os; from pathlib import Path; import torch_linear_assignment as package, rfdetr.models.matcher, rfdetr.models._assignment; origin = Path(package.__file__).resolve(); checkout = Path(os.environ['TLA_CHECKOUT']).resolve(); expected = checkout / 'src/torch_linear_assignment/__init__.py'; assert origin == expected, f'torch_linear_assignment is not imported from the checkout: {origin}'; version = m.version('rfdetr'); assert version == '1.12.1', version; print(f'rfdetr {version} | torch_linear_assignment from {origin}')"

test: install-dev
	$(PYTHON) -m pytest tests/unittests/ benchmarks/_tests/ -v

test-rfdetr: check-rfdetr
	$(PYTHON) -m pytest tests/integrations/test_rfdetr.py tests/integrations/test_rfdetr_gpu.py -v

# A current package must run Triton on every row the public call sends to the GPU.
# Batches it deliberately solves with SciPy on the host, such as a single problem,
# are recorded as scipy_host_routed, which the triton expectation accepts.
benchmark:
	@set -e; \
	benchmark_dir=$$(mktemp -d); \
	trap 'rm -rf "$$benchmark_dir"' EXIT; \
	cp benchmarks/benchmark.py "$$benchmark_dir/benchmark.py"; \
	package_version=$$(cd "$$benchmark_dir" && $(PYTHON) -c "import importlib.metadata as m; installed = {d.metadata['Name']: d.version for d in m.distributions()}; print(installed.get('torch-hungarian') or installed.get('torch-linear-assignment') or '')"); \
	if [ "$$package_version" = "0.0.6" ]; then expected_implementation=legacy_cuda; else expected_implementation=triton; fi; \
	TLA_BENCHMARK_SOURCE_PATH="$(CURDIR)/benchmarks/benchmark.py" \
	TLA_BENCHMARK_GIT_REVISION="$$(git rev-parse HEAD)" \
	env -u CUDA_LAUNCH_BLOCKING $(PYTHON) "$$benchmark_dir/benchmark.py" \
		--expect-package-version "$$package_version" \
		--expect-implementation "$$expected_implementation" \
		$(BENCHMARK_ARGS)

benchmark-evidence:
	$(MAKE) benchmark BENCHMARK_ARGS="--backends scipy,triton --workers 300 --tasks 100,300,600 --batches 208 --dtypes float32 --validation-modes off,nonfinite_only,infeasibility_flag_only,full --process-rounds 5 --backend-order alternate --warmup 3 --repetitions 30 --expect-implementation triton $(BENCHMARK_ARGS)"

# Recorded baselines for kernel changes: the public call, the private Triton
# backend with and without validation, and CUDA-event solver time per row.
benchmark-rfdetr:
	$(MAKE) benchmark BENCHMARK_ARGS="--preset rfdetr --backends scipy,public_cuda,triton --dtypes float32 $(BENCHMARK_ARGS)"

benchmark-wide:
	$(MAKE) benchmark BENCHMARK_ARGS="--preset wide --backends scipy,public_cuda,triton --dtypes float32 $(BENCHMARK_ARGS)"

# Keep the rounds, warmup and repetitions in step with _PRESET_DEFAULT_ARGS in .modal/runner.py.
benchmark-readme:
	$(MAKE) benchmark BENCHMARK_ARGS="--preset readme --backends scipy,public_cuda,triton --dtypes float32 --process-rounds 5 --warmup 3 --repetitions 30 $(BENCHMARK_ARGS)"

validate-cpu: test

# Reports the device it validated against, so benchmark numbers pasted into a PR
# carry their hardware. Exits 0 with a notice when no CUDA device is visible.
validate-gpu: test
	@set -e; \
	if ! $(PYTHON) -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then \
		echo "GPU lane skipped: no CUDA device visible"; \
		exit 0; \
	fi; \
	echo "GPU validation: local run; hosted Modal GPU tests run on pushes to main and develop, manual dispatch, and the run-gpu-tests label"; \
	$(PYTHON) -c "import platform, sys; print(f'Python: {sys.version.split()[0]} | platform: {platform.platform()}')"; \
	$(PYTHON) -c "import importlib.metadata as m, importlib.util as u; print('Triton:', m.version('triton') if u.find_spec('triton') else 'unavailable')"; \
	$(PYTHON) -c "import torch; p = torch.cuda.get_device_properties(0); print(f'GPU: {p.name} sm_{p.major}{p.minor} | torch {torch.__version__} | cuda {torch.version.cuda}')"

# This target is a fail-closed acceptance gate: a skipped test must not be
# mistaken for evidence that the private backend and public dispatch work across GPUs.
validate-gpu-multi: install-dev
	@set -e; \
	$(PYTHON) -c "import importlib, importlib.metadata as m, importlib.util as u, platform, re, sys, torch; triton = m.version('triton') if u.find_spec('triton') else 'unavailable'; print('Python:', sys.version.replace(chr(10), ' ')); print(f'Platform: {platform.platform()}'); print(f'Torch: {torch.__version__}'); print(f'Torch CUDA: {torch.version.cuda}'); print(f'Triton: {triton}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count()}'); [print(f'GPU {index}: name={torch.cuda.get_device_properties(index).name} | compute_capability={torch.cuda.get_device_capability(index)[0]}.{torch.cuda.get_device_capability(index)[1]} | total_memory_bytes={torch.cuda.get_device_properties(index).total_memory} | multiprocessors={torch.cuda.get_device_properties(index).multi_processor_count}') for index in range(torch.cuda.device_count())]; version = re.match(r'(\\d+)\\.(\\d+)', torch.__version__); eligible = [index for index in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(index) >= (8, 0)]; valid = sys.platform == 'linux' and torch.cuda.is_available() and torch.version.cuda is not None and version is not None and tuple(map(int, version.groups())) >= (2, 4) and u.find_spec('triton') is not None and len(eligible) >= 2; sys.exit(0 if valid else 'validate-gpu-multi requires Linux, CUDA-enabled PyTorch 2.4+, Triton, and at least two visible GPUs with compute capability >= 8.0')"; \
	if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo "nvidia-smi: unavailable"; fi; \
	$(PYTHON) -m pytest -v \
		tests/unittests/test_triton.py::test_batch_linear_assignment_compiled_isolates_two_cuda_devices \
		tests/unittests/test_triton.py::test_public_cuda_solve_runs_on_the_cost_device_without_a_device_context

validate: export CUDA_LAUNCH_BLOCKING := 1
validate: validate-cpu validate-gpu

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
