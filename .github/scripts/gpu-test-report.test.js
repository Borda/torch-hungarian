'use strict';

// Run with `node --test .github/scripts/*.test.js`; no dependencies beyond Node itself.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');

const { buildReport, legTitle, parseLegResults, report, summaryLine, COMMENT_HARD_LIMIT } = require('./gpu-test-report.js');

const GITHUB_COMMENT_LIMIT = 65536;
// Final lines as pytest 9.2 prints them: between `=` rules after a session header, or bare with `-q`.
const HEADER = '============================= test session starts ==============================';
const PASSED = `${HEADER}\n=============================== 1 passed in 0.01s ================================`;
const MIXED = '==================== 1 failed, 1 passed, 1 skipped in 0.01s ====================';

/** Write one log per device count into a fresh directory; `null` leaves a leg's log out. */
function logs(files) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-test-report-'));
  for (const [devices, content] of Object.entries(files)) {
    if (content === null) continue;
    const file = path.join(dir, 'gpu-pytest-output-' + devices + 'gpu', 'pytest-output.log');
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, content);
  }
  return dir;
}

function build(overrides) {
  return buildReport({ legs: [1, 2], jobResult: 'success', runUrl: 'https://run', ...overrides });
}

test('legTitle pluralises the device count', () => {
  assert.equal(legTitle(1), '1 GPU');
  assert.equal(legTitle(2), '2 GPUs');
});

test('parseLegResults reads the leg job names and ignores other jobs', () => {
  const jobs = [
    { name: 'gpu-tests-label / gpu-tests-run (1 GPU)', conclusion: 'success' },
    { name: 'gpu-tests-label / gpu-tests-run (2 GPU)', conclusion: 'failure' },
    { name: 'gpu-tests-label / gpu-tests-report', conclusion: null },
    { name: 'gpu-benchmarks-label / gpu-benchmarks-run (rfdetr)', conclusion: 'success' },
  ];
  assert.deepEqual(parseLegResults(jobs), { 1: 'success', 2: 'failure' });
});

// Each pytest outcome mix must come through, including runs where nothing passed or failed.
const SUMMARY_LINES = [
  ['mixed outcomes', MIXED, '1 failed, 1 passed, 1 skipped in 0.01s'],
  ['only skipped tests', '============================== 1 skipped in 0.00s ==============================', '1 skipped in 0.00s'],
  ['only errors', '=============================== 1 error in 0.04s ===============================', '1 error in 0.04s'],
  ['no tests ran', '============================ no tests ran in 0.00s =============================', 'no tests ran in 0.00s'],
  ['every test deselected', '============================ 3 deselected in 0.00s =============================', '3 deselected in 0.00s'],
  ['a warning', '========================= 1 passed, 1 warning in 0.00s =========================', '1 passed, 1 warning in 0.00s'],
  ['a run over a minute', '=== 2 failed, 40 passed in 75.10s (0:01:15) ===', '2 failed, 40 passed in 75.10s (0:01:15)'],
  ['quiet mode without rules', '1 failed, 1 passed, 1 skipped in 0.01s', '1 failed, 1 passed, 1 skipped in 0.01s'],
];
for (const [name, line, expected] of SUMMARY_LINES) {
  test(`summaryLine reads pytest's final line with ${name}`, () => {
    const header = line.startsWith('=') ? `${HEADER}\n` : '';
    assert.equal(summaryLine(`${header}collected 3 items\n\ntests/test_x.py::test_a PASSED\n${line}\n`), expected);
  });
}

test('summaryLine takes the last summary line and ignores diagnostics that mention passed or failed tests', () => {
  const log = [
    HEADER,
    '=== 3 passed in 1.00s ===',
    'AssertionError: expected 3 passed, got 2 failed',
    MIXED,
    "E   assert 'failed' == 'passed'",
    'FAILED tests/test_x.py::test_b - 2 failed in 0.10s',
    '',
  ].join('\n');
  assert.equal(summaryLine(log), '1 failed, 1 passed, 1 skipped in 0.01s');
});

test('summaryLine returns nothing when pytest did not finish', () => {
  assert.equal(summaryLine('collected 3 items\nAssertionError: 2 failed, 1 passed\n'), '');
});

test('summaryLine ignores a bare totals-like line in a verbose run that did not finish', () => {
  const log = [HEADER, 'collected 3 items', 'tests/test_x.py::test_a 2 failed in 0.10s', '2 failed in 0.10s', 'Fatal Python error: Segmentation fault', ''].join('\n');
  assert.equal(summaryLine(log), '');
});

test('summaryLine ignores a bare totals line in a verbose run even when it is the last line', () => {
  assert.equal(summaryLine([HEADER, 'collected 3 items', '2 failed in 0.10s', ''].join('\n')), '');
});

test('summaryLine takes a bare totals line only as the last line of a quiet run', () => {
  assert.equal(summaryLine('collected 3 items\n2 failed in 0.10s\nKilled\n'), '');
  assert.equal(summaryLine('.F\n2 failed in 0.10s\n\n'), '2 failed in 0.10s');
});

test('summaryLine reads a quiet run whose log ends with the runner note that no test passed', () => {
  const log = 'sss\n3 skipped in 0.01s\n\nNO TEST PASSED: no selected test passed: every one skipped or none ran, so the run proves nothing on this GPU\n';
  assert.equal(summaryLine(log), '3 skipped in 0.01s');
});

test('summaryLine keeps the ruled totals line when interpreter shutdown output follows it', () => {
  const log = [HEADER, 'collected 1 item', PASSED, 'Exception ignored in: <function shutdown>', ''].join('\n');
  assert.equal(summaryLine(log), '1 passed in 0.01s');
});

test('summaryLine never takes a line ruled on one side only as the totals', () => {
  assert.equal(summaryLine([HEADER, '=== 2 failed in 0.10s', 'Killed', ''].join('\n')), '');
});

test('buildReport gives each leg its own heading, outcome and summary', () => {
  const dir = logs({ 1: `${HEADER}\n======= 40 passed, 2 skipped in 12.00s =======\n`, 2: `${HEADER}\n==== 2 failed in 3.00s ====\n` });
  const body = build({ jobResult: 'failure', legResults: { 1: 'success', 2: 'failure' }, outputDir: dir });
  assert.match(body, /^## ❌ GPU test results/);
  assert.match(body, /\*\*Job result:\*\* ❌ `failure`/);
  assert.match(body, /### ✅ 1 GPU\n\n\*\*Summary:\*\* `40 passed, 2 skipped in 12\.00s`\n/);
  assert.match(body, /### ❌ 2 GPUs — failed\n\n\*\*Summary:\*\* `2 failed in 3\.00s`\n/);
  assert.match(body, /\[Workflow run\]\(https:\/\/run\)$/);
});

test('buildReport uses the first line of the leg totals file in place of printed totals', () => {
  const forged = `${HEADER}\n=== 99 passed in 0.01s ===\n`;
  const outputDir = logs({ 1: forged, 2: PASSED });
  fs.writeFileSync(path.join(outputDir, 'gpu-pytest-output-1gpu', 'pytest-totals.txt'), '3 passed in 0.25s\n99 passed in 1.00s\n');
  const body = build({ legResults: { 1: 'success', 2: 'success' }, outputDir });
  assert.ok(body.includes('### ✅ 1 GPU\n\n**Summary:** `3 passed in 0.25s`\n'));
  assert.ok(body.includes('### ✅ 2 GPUs\n\n**Summary:** `1 passed in 0.01s`\n'));
  assert.ok(body.includes(forged));
});

for (const [name, totals] of [['no', null], ['an empty', '']]) {
  test(`buildReport reads log totals with ${name} totals file`, () => {
    const outputDir = logs({ 1: PASSED });
    if (totals !== null) fs.writeFileSync(path.join(outputDir, 'gpu-pytest-output-1gpu', 'pytest-totals.txt'), totals);
    const body = build({ legs: [1], legResults: { 1: 'success' }, outputDir });
    assert.ok(body.includes('### ✅ 1 GPU\n\n**Summary:** `1 passed in 0.01s`\n'));
  });
}

test('buildReport flags no test passed when the totals file records only skips', () => {
  const outputDir = logs({ 1: PASSED });
  fs.writeFileSync(path.join(outputDir, 'gpu-pytest-output-1gpu', 'pytest-totals.txt'), '2 skipped in 0.25s\n');
  const body = build({ legs: [1], legResults: { 1: 'success' }, outputDir });
  assert.match(body, /^## ⚠️ GPU test results/);
  assert.ok(body.includes('### ⚠️ 1 GPU — no test passed\n\n**Summary:** `2 skipped in 0.25s`\n'));
});

test('buildReport tells cancelled and skipped legs apart from failed ones', () => {
  const body = build({ legs: [1, 2, 4], jobResult: 'cancelled', legResults: { 1: 'failure', 2: 'cancelled', 4: 'skipped' }, outputDir: logs({}) });
  assert.match(body, /^## 🚫 GPU test results\n\n\*\*Job result:\*\* 🚫 `cancelled`/);
  assert.match(body, /### ❌ 1 GPU — failed\n/);
  assert.match(body, /### 🚫 2 GPUs — cancelled\n/);
  assert.match(body, /### ⏭️ 4 GPUs — skipped\n/);
});

test('buildReport says so when a log has no pytest summary line', () => {
  const body = build({ legs: [1], legResults: { 1: 'failure' }, outputDir: logs({ 1: 'Fatal Python error: Segmentation fault\n' }) });
  assert.match(body, /### ❌ 1 GPU — failed\n\n\*\*Summary:\*\* the log has no pytest summary line; pytest may not have finished, see the log\.\n/);
});

test('buildReport strips terminal colour codes from the log', () => {
  const body = build({ legs: [1], outputDir: logs({ 1: `\x1b[32m${PASSED}\x1b[0m\n` }) });
  assert.doesNotMatch(body, /\x1b/);
  assert.match(body, /\*\*Summary:\*\* `1 passed in 0\.01s`/);
});

test('buildReport fences a log with a longer fence than any it contains', () => {
  const log = 'captured stdout\n```\n</details>\n## not a heading\n`````\n' + PASSED + '\n';
  const body = build({ legs: [1], outputDir: logs({ 1: log }) });
  assert.ok(body.includes(`<summary>Full test output</summary>\n\n\`\`\`\`\`\`\n${log}\`\`\`\`\`\`\n</details>`));
});

test('buildReport puts the tested commit line under the job result, and nothing when there is none', () => {
  const line = '**Tested commit:** [`aaaaaaa`](https://c) · the current pull request head';
  const outputDir = logs({});
  assert.match(build({ commitLine: line, outputDir }), /`success`\n\n\*\*Tested commit:\*\* \[`aaaaaaa`\]/);
  assert.doesNotMatch(build({ outputDir }), /Tested commit/);
});

test('buildReport keeps a missing leg result unknown while preserving known outcomes', () => {
  const body = build({ jobResult: 'failure', legResults: { 2: 'failure' }, outputDir: logs({ 1: `${PASSED}\n` }) });
  assert.match(body, /\*\*Job result:\*\* ❌/);
  assert.match(body, /### ❔ 1 GPU — result unavailable[^]*1 passed in 0\.01s/);
  assert.match(body, /### ❌ 2 GPUs/);
});

test('buildReport describes a missing artifact without attributing a failure', () => {
  const body = build({ legResults: { 1: 'success', 2: 'success' }, outputDir: logs({ 1: `${PASSED}\n`, 2: null }) });
  assert.match(body, /^## ⚠️ GPU test results\n\n\*\*Job result:\*\* ✅ `success`/);
  assert.match(body, /### ⚠️ 2 GPUs — pytest log missing\n\nPytest log unavailable/);
  assert.match(body, /### ✅ 1 GPU[^]*1 passed in 0\.01s/);
});

// A successful leg whose log proves no finished session never reads as passed.
for (const [name, log, label] of [
  ['empty', '', 'pytest log missing'],
  ['only blank lines', '\n \n', 'pytest log missing'],
  ['without a totals line', 'collected 3 items\n', 'pytest summary missing'],
]) {
  test(`buildReport flags a successful leg whose log is ${name}`, () => {
    const body = build({ legs: [1], legResults: { 1: 'success' }, outputDir: logs({ 1: log }) });
    assert.match(body, /^## ⚠️ GPU test results/);
    assert.ok(body.includes(`### ⚠️ 1 GPU — ${label}\n`), body);
  });
}

test('summaryLine ignores printed totals that a fatal interpreter error follows', () => {
  const log = [HEADER, 'collected 1 item', '==== 2 failed in 0.10s ====', 'Fatal Python error: Segmentation fault', ''].join('\n');
  assert.equal(summaryLine(log), '');
});

test('summaryLine keeps a quiet run totals line when an interpreter shutdown notice follows it', () => {
  const log = ['.', '1 passed in 0.10s', 'Exception ignored in: <function shutdown>', 'Traceback (most recent call last):', ''].join('\n');
  assert.equal(summaryLine(log), '1 passed in 0.10s');
});

test('summaryLine reads a quiet run bare totals, not a ruled line a test printed before them', () => {
  const log = ['.F   [100%]', '--- Captured stdout call ---', '==== 9 passed in 0.10s ====', '1 failed, 1 passed in 0.01s', ''].join('\n');
  assert.equal(summaryLine(log), '1 failed, 1 passed in 0.01s');
});

test('summaryLine takes no ruled line from a run without a session header', () => {
  assert.equal(summaryLine('.\n==== 9 passed in 0.10s ====\nKilled\n'), '');
});

test('summaryLine ignores quiet totals that a fatal interpreter error follows after a shutdown notice', () => {
  const log = ['.', '1 passed in 0.10s', 'Exception ignored in: <function shutdown>', 'Fatal Python error: Aborted', ''].join('\n');
  assert.equal(summaryLine(log), '');
});

// A successful leg is green only when its totals record a passed test, as the runner's own gate requires.
for (const [totals, top] of [
  ['1 skipped, 2 deselected in 0.00s', '⚠️ 1 GPU — no test passed'],
  ['no tests ran in 0.00s', '⚠️ 1 GPU — no test passed'],
  ['2 xfailed in 0.00s', '⚠️ 1 GPU — no test passed'],
  ['0 passed, 1 skipped in 0.01s', '⚠️ 1 GPU — no test passed'],
  ['0 xpassed in 0.01s', '⚠️ 1 GPU — no test passed'],
  ['1 skipped in 0.01s (1 passed)', '⚠️ 1 GPU — no test passed'],
  ['1 xpassed in 0.00s', '✅ 1 GPU'],
  ['3 passed, 1 skipped in 0.00s', '✅ 1 GPU'],
]) {
  test(`buildReport heads a successful leg with totals "${totals}" as "${top}"`, () => {
    const body = build({ legs: [1], legResults: { 1: 'success' }, outputDir: logs({ 1: `${HEADER}\n=== ${totals} ===\n` }) });
    assert.ok(body.startsWith(`## ${top.split(' ')[0]} GPU test results`), body);
    assert.ok(body.includes(`### ${top}\n`), body);
  });
}

test('buildReport truncates a log that does not fit and says where the full one is', () => {
  const body = build({ outputDir: logs({ 1: 'row\n'.repeat(60000), 2: 'short' }) });
  assert.match(body, /\.\.\. truncated, see the workflow artifact/);
  assert.match(body, /short\n```\n<\/details>/);
});

test('buildReport keeps the comment under the GitHub limit with huge logs on every leg', () => {
  const legs = [1, 2, 4, 8];
  const files = Object.fromEntries(legs.map(devices => [devices, 'row\n'.repeat(60000)]));
  const body = build({ legs, outputDir: logs(files) });
  assert.ok(body.length < GITHUB_COMMENT_LIMIT, `comment is ${body.length} characters`);
});

test('buildReport keeps a comment of wide-character logs under the limit in bytes, cut between characters', () => {
  const legs = [1, 2, 4, 8];
  const files = Object.fromEntries(legs.map(devices => [devices, '─😀'.repeat(60000)]));
  const body = build({ legs, outputDir: logs(files) });
  assert.ok(Buffer.byteLength(body, 'utf8') < GITHUB_COMMENT_LIMIT, `comment is ${Buffer.byteLength(body, 'utf8')} bytes`);
  assert.equal(Buffer.from(body, 'utf8').toString('utf8'), body);
});

test('buildReport posts a pointer when the headings alone are too long', () => {
  const legs = Array.from({ length: 3000 }, (_, index) => index + 1);
  const body = build({ legs, outputDir: logs({}) });
  assert.match(body, /too long for a comment/);
  assert.ok(body.length < COMMENT_HARD_LIMIT);
});

/** Stand-ins for the objects `actions/github-script` passes in. */
function harness({ jobs, postFails = false } = {}) {
  const calls = { comments: [], warnings: [] };
  const github = {
    rest: {
      actions: {
        listJobsForWorkflowRun: async () => {
          if (!jobs) throw new Error('no access');
          return { data: { jobs } };
        },
      },
      issues: {
        createComment: async args => {
          if (postFails) throw new Error('rejected');
          calls.comments.push(args);
        },
      },
    },
  };
  const core = { warning: message => calls.warnings.push(message) };
  const context = {
    repo: { owner: 'owner', repo: 'repo' },
    runId: 42,
    payload: { repository: { html_url: 'https://github.com/owner/repo' }, pull_request: { number: 7 } },
  };
  return { github, core, context, calls };
}

const env = { LEGS: '[1,2]', GPU_JOB_RESULT: 'success' };

test('report comments each leg on the pull request', async () => {
  const jobs = [
    { name: 'gpu-tests-label / gpu-tests-run (1 GPU)', conclusion: 'success' },
    { name: 'gpu-tests-label / gpu-tests-run (2 GPU)', conclusion: 'failure' },
  ];
  const { calls, ...rest } = harness({ jobs });
  await report({ ...rest, env, outputDir: logs({ 1: `${PASSED}\n`, 2: `${HEADER}\n== 1 failed in 0.10s ==\n` }) });
  assert.equal(calls.comments.length, 1);
  assert.equal(calls.comments[0].issue_number, 7);
  assert.match(calls.comments[0].body, /### ✅ 1 GPU/);
  assert.match(calls.comments[0].body, /### ❌ 2 GPUs — failed/);
  assert.match(calls.comments[0].body, /actions\/runs\/42\)$/);
});

test('report keeps individual results unknown when the jobs request fails', async () => {
  const { calls, ...rest } = harness();
  await report({ ...rest, env: { ...env, GPU_JOB_RESULT: 'failure' }, outputDir: logs({ 1: `${PASSED}\n` }) });
  assert.equal(calls.warnings.length, 1);
  assert.match(calls.warnings[0], /per-leg job results/);
  assert.match(calls.comments[0].body, /### ❔ 1 GPU — result unavailable/);
  assert.match(calls.comments[0].body, /### ❔ 2 GPUs — result unavailable/);
});

test('report rejects when GitHub refuses the comment so the workflow step fails', async () => {
  const { calls, ...rest } = harness({ jobs: [], postFails: true });
  await assert.rejects(report({ ...rest, env, outputDir: logs({}) }), /rejected/);
  assert.equal(calls.comments.length, 0);
});
