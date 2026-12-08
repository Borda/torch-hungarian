# AGENTS.md

Instructions for coding agents working in this repository. On code and test design they win over general style guides and agent defaults.

## Simplicity first

This rule is strict. The library is small: a Triton kernel, a SciPy fallback and three public functions. Keep code, tests and tooling easy to read in one sitting.

- Write the simplest code that does the job. Give up about 1% of performance rather than accept an over-engineered or over-complex implementation.
- Build only what a current user or release decision needs. No options, modes, hooks or abstractions for later.
- Reuse before writing: this repository first, then `torch`, `scipy`, `triton` and the standard library. No new runtime dependency.
- Ask the owner before adding a module, a public name or flag, a second code path, or a change much larger than the request suggests.
- Review comments, automated ones included, are suggestions. Decline one that adds machinery for a failure nobody has seen, and say why.
- Existing code that breaks these rules is not a precedent. Do not copy it, and do not rewrite it unasked.

## Library code (`src/`)

- A performance change ships only when `benchmarks/revision_ab.py` passes it against the latest release.
- Do not add per-GPU, per-dtype or per-shape kernel variants, or autotuning, for a small or noisy gain.
- Check input once at the public boundary. Inner code trusts it.
- A tuned constant carries a comment with the measurement or reason behind it.

## Reliability

- Fail loudly with a clear error or an `assert`. No retries, resume logic, silent fallbacks or compatibility shims without a failure that actually happened. The documented SciPy fallback stays.
- Do not add a pre-check for something that already fails with a readable error.
- Keep one way to do each thing. Remove the old path when a new one replaces it.

## Tests

- Test public behaviour, with SciPy as the oracle.
- Test new behaviour and fixed bugs, not every branch, helper, argument parser or message text.
- Parametrize instead of copying a test.
- Mock only external boundaries, such as the GPU, a subprocess or a missing package. A test that needs a stack of mocks means the code should be simpler or the test should go.
- Write fixed mocks as decorators (`@patch.object`, `@patch.dict`).
- Tests much larger than the code they cover are a warning sign. Cut them.

## Tooling (`benchmarks/`, `.github/`, `.modal/`)

- Tooling is not the product. Test only logic whose silent mistake would change a release decision, such as the gate verdict.
- CI Python of five or more lines goes to `.github/scripts/` as plain top-level code that reads `os.environ`: no `argparse`, `main()`, long docstring or unit test.
- Prefer one flat loop with a visible total over nested loops.
- Benchmarks share one parametrised harness. A new case, preset, backend or call is a row of parameters, not a new script, target or code branch.
- Move code that appears twice in benchmarks or tooling into one shared helper.
- Do not thread a new type or parameter through many functions to support one more variant.
- Keep docstrings short.
