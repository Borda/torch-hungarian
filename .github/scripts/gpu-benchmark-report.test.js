'use strict';

// Run with `node --test .github/scripts/*.test.js`; no dependencies beyond Node itself.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');

const { buildReport, report } = require('./gpu-benchmark-report.js');

const GITHUB_COMMENT_LIMIT = 65536;

/** Write benchmark outputs into a fresh directory; `null` leaves a file out. */
function outputs(files) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-benchmark-report-'));
  for (const [name, content] of Object.entries(files)) {
    if (content !== null) fs.writeFileSync(path.join(dir, name), content);
  }
  return dir;
}

const jsonl = records => records.map(record => JSON.stringify(record)).join('\n');
const failure = detail => ({ status: 'worker_failed', backend: 'triton', shape: { batch: 1, workers: 2, tasks: 3 }, detail });
const measured = { status: 'measured', backend: 'triton', shape: { batch: 1, workers: 2, tasks: 3 } };

function build(overrides) {
  return buildReport({ presets: ['rfdetr', 'wide'], jobResult: 'success', gpu: 'L4', runUrl: 'https://run', ...overrides });
}

test('buildReport marks the run and each preset with its own outcome', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table', 'benchmark-rfdetr.jsonl': jsonl([measured]), 'benchmark-wide.txt': 'table' });
  const { body } = build({ jobResult: 'failure', presetResults: { rfdetr: 'success', wide: 'failure' }, outputDir: dir });
  assert.match(body, /^## ❌ GPU benchmark results/);
  assert.match(body, /\*\*Job result:\*\* ❌ `failure` · \*\*GPU:\*\* L4/);
  assert.match(body, /### ✅ Preset `rfdetr`\n/);
  assert.match(body, /### ❌ Preset `wide` — failed\n/);
  assert.match(body, /\[Workflow run\]\(https:\/\/run\)$/);
});

test('buildReport never shows a preset without results as passed, even when its job succeeded', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table', 'benchmark-rfdetr.jsonl': jsonl([measured]) });
  const { body, comment } = build({ presetResults: { rfdetr: 'success', wide: 'success' }, outputDir: dir });
  for (const text of [body, comment]) {
    assert.match(text, /^## ⚠️ GPU benchmark results\n\n\*\*Job result:\*\* ✅ `success`/);
    assert.match(text, /### ✅ Preset `rfdetr`\n/);
    assert.match(text, /### ⚠️ Preset `wide` — results missing\n\nThe job succeeded, but neither its results table nor its JSONL records were found; the artifact download may have failed/);
    assert.doesNotMatch(text, /### ✅ Preset `wide`/);
  }
});

// A successful job whose JSONL is missing or holds no record left no evidence, so it never reads as passed.
for (const [name, records] of [
  ['missing', null],
  ['empty', ''],
  ['only blank lines', '\n \n\r\n'],
]) {
  test(`buildReport flags a successful preset whose JSONL is ${name} beside its table`, () => {
    const files = { 'benchmark-wide.txt': 'table' };
    if (records !== null) files['benchmark-wide.jsonl'] = records;
    const { body, comment } = build({ presets: ['wide'], presetResults: { wide: 'success' }, outputDir: outputs(files) });
    for (const text of [body, comment]) {
      assert.match(text, /^## ⚠️ GPU benchmark results\n\n\*\*Job result:\*\* ✅ `success`/);
      assert.match(text, /### ⚠️ Preset `wide` — JSONL records missing\n/);
      assert.doesNotMatch(text, /✅ Preset/);
    }
  });
}

for (const [name, records] of [
  ['only a JSON null', 'null\n'],
  ['only unmeasured records', jsonl([failure('boom')])],
]) {
  test(`buildReport flags a successful preset whose JSONL holds ${name}`, () => {
    const dir = outputs({ 'benchmark-wide.txt': 'table', 'benchmark-wide.jsonl': records });
    const { body, comment } = build({ presets: ['wide'], presetResults: { wide: 'success' }, outputDir: dir });
    for (const text of [body, comment]) {
      assert.match(text, /^## ⚠️ GPU benchmark results/);
      assert.match(text, /### ⚠️ Preset `wide` — no measured record\n\nThe JSONL holds no measured record\.\n\n\*\*Limitations/);
    }
  });
}

test('buildReport reads an empty results table as a missing one', () => {
  const dir = outputs({ 'benchmark-wide.txt': '\n', 'benchmark-wide.jsonl': jsonl([measured]) });
  const { body } = build({ presets: ['wide'], presetResults: { wide: 'success' }, outputDir: dir });
  assert.match(body, /### ⚠️ Preset `wide` — results table missing\n/);
});

test('buildReport keeps the comment under the GitHub limit with many long failures and big tables', () => {
  const failures = jsonl(Array.from({ length: 30 }, () => failure('x'.repeat(4000))));
  const dir = outputs({
    'benchmark-rfdetr.txt': 'row\n'.repeat(60000),
    'benchmark-rfdetr.jsonl': failures,
    'benchmark-wide.txt': 'row\n'.repeat(60000),
    'benchmark-wide.jsonl': failures,
  });
  const { comment } = build({ jobResult: 'failure', outputDir: dir });
  assert.ok(comment.length < GITHUB_COMMENT_LIMIT, `comment is ${comment.length} characters`);
});

/** Stand-ins for the objects `actions/github-script` passes in. */
function harness({ pullRequest = { number: 7 }, jobs, postFails = false } = {}) {
  const calls = { comments: [], warnings: [], summary: [] };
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
  const core = {
    summary: { addRaw: text => ({ write: async () => calls.summary.push(text) }) },
    warning: message => calls.warnings.push(message),
  };
  const context = {
    repo: { owner: 'owner', repo: 'repo' },
    runId: 42,
    payload: { repository: { html_url: 'https://github.com/owner/repo' }, pull_request: pullRequest },
  };
  return { github, core, context, calls };
}

const env = { PRESETS: '["rfdetr"]', JOB_RESULT: 'success', GPU: 'L4' };

test('report writes the summary and comments on a pull request', async () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table', 'benchmark-rfdetr.jsonl': jsonl([measured]) });
  const { calls, ...rest } = harness({ jobs: [{ name: 'gpu-benchmarks-label / gpu-benchmarks-run (rfdetr)', conclusion: 'success' }] });
  await report({ ...rest, env, outputDir: dir });
  assert.equal(calls.summary.length, 1);
  assert.equal(calls.comments.length, 1);
  assert.equal(calls.comments[0].issue_number, 7);
  assert.match(calls.comments[0].body, /### ✅ Preset `rfdetr`/);
  assert.match(calls.comments[0].body, /actions\/runs\/42\)$/);
});

test('report writes only the summary outside a pull request', async () => {
  const { calls, ...rest } = harness({ pullRequest: null, jobs: [] });
  await report({ ...rest, env, outputDir: outputs({}) });
  assert.equal(calls.summary.length, 1);
  assert.deepEqual(calls.comments, []);
});
