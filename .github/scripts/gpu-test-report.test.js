'use strict';

// Run with `node --test .github/scripts/*.test.js`; no dependencies beyond Node itself.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');

const { buildReport, report } = require('./gpu-test-report.js');

const GITHUB_COMMENT_LIMIT = 65536;
// Final lines as pytest 9.2 prints them: between `=` rules after a session header, or bare with `-q`.
const HEADER = '============================= test session starts ==============================';
const PASSED = `${HEADER}\n=============================== 1 passed in 0.01s ================================`;

/** Write each leg's log and any totals into a fresh artifact directory. */
function logs(files, totals = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-test-report-'));
  for (const [devices, content] of Object.entries(files)) {
    if (content === null) continue;
    const file = path.join(dir, 'gpu-pytest-output-' + devices + 'gpu', 'pytest-output.log');
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, content);
    if (devices in totals) fs.writeFileSync(path.join(path.dirname(file), 'pytest-totals.txt'), totals[devices]);
  }
  return dir;
}

function build(overrides) {
  return buildReport({ legs: [1, 2], jobResult: 'success', runUrl: 'https://run', ...overrides });
}

test('buildReport gives each leg its own heading, outcome and summary', () => {
  const dir = logs({ 1: PASSED, 2: 'log' }, { 1: '40 passed, 2 skipped in 12.00s\n', 2: '2 failed in 3.00s\n' });
  const body = build({ jobResult: 'failure', legResults: { 1: 'success', 2: 'failure' }, outputDir: dir });
  assert.match(body, /^## ❌ GPU test results/);
  assert.match(body, /\*\*Job result:\*\* ❌ `failure`/);
  assert.match(body, /### ✅ 1 GPU\n\n\*\*Summary:\*\* `40 passed, 2 skipped in 12\.00s`\n/);
  assert.match(body, /### ❌ 2 GPUs — failed\n\n\*\*Summary:\*\* `2 failed in 3\.00s`\n/);
  assert.match(body, /\[Workflow run\]\(https:\/\/run\)$/);
});

test('buildReport flags missing totals even when the log contains passing counts', () => {
  const outputDir = logs({ 1: PASSED });
  const body = build({ legs: [1], legResults: { 1: 'success' }, outputDir });
  assert.match(body, /^## ⚠️ GPU test results/);
  assert.match(body, /### ⚠️ 1 GPU — pytest summary missing\n/);
});

test('buildReport describes a missing artifact without attributing a failure', () => {
  const body = build({ legResults: { 1: 'success', 2: 'success' }, outputDir: logs({ 1: PASSED, 2: null }, { 1: '1 passed in 0.01s\n' }) });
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

test('buildReport keeps the comment under the GitHub limit with huge logs on every leg', () => {
  const legs = [1, 2, 4, 8];
  const files = Object.fromEntries(legs.map(devices => [devices, 'row\n'.repeat(60000)]));
  const body = build({ legs, outputDir: logs(files) });
  assert.ok(body.length < GITHUB_COMMENT_LIMIT, `comment is ${body.length} characters`);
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
  const outputDir = logs({ 1: PASSED, 2: 'log' }, { 1: '1 passed in 0.01s\n', 2: '1 failed in 0.10s\n' });
  await report({ ...rest, env, outputDir });
  assert.equal(calls.comments.length, 1);
  assert.equal(calls.comments[0].issue_number, 7);
  assert.match(calls.comments[0].body, /### ✅ 1 GPU/);
  assert.match(calls.comments[0].body, /### ❌ 2 GPUs — failed/);
  assert.match(calls.comments[0].body, /actions\/runs\/42\)$/);
});

test('report rejects when GitHub refuses the comment so the workflow step fails', async () => {
  const { calls, ...rest } = harness({ jobs: [], postFails: true });
  await assert.rejects(report({ ...rest, env, outputDir: logs({}) }), /rejected/);
  assert.equal(calls.comments.length, 0);
});
