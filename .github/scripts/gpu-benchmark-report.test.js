'use strict';

// Run with `node --test .github/scripts/*.test.js`; no dependencies beyond Node itself.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');

const {
  buildReport,
  clip,
  codeFence,
  describeLimitations,
  heading,
  icon,
  inlineCode,
  parsePresetResults,
  readRecords,
  report,
  COMMENT_HARD_LIMIT,
  SUMMARY_HARD_LIMIT_BYTES,
} = require('./gpu-benchmark-report.js');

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

test('icon is a green check only for success and tells the other outcomes apart', () => {
  assert.equal(icon('success'), '✅');
  assert.equal(icon('failure'), '❌');
  assert.equal(icon('cancelled'), '🚫');
  assert.equal(icon('skipped'), '⏭️');
  assert.equal(icon(undefined), '❔');
  assert.equal(icon('timed_out'), '❌');
});

test('heading names every outcome but success in words', () => {
  assert.equal(heading('success', 'Preset `wide`'), '✅ Preset `wide`');
  assert.equal(heading('failure', '2 GPUs'), '❌ 2 GPUs — failed');
  assert.equal(heading('cancelled', '2 GPUs'), '🚫 2 GPUs — cancelled');
  assert.equal(heading('skipped', '2 GPUs'), '⏭️ 2 GPUs — skipped');
  assert.equal(heading(undefined, '1 GPU'), '❔ 1 GPU — result unavailable');
  assert.equal(heading('timed_out', '1 GPU'), '❌ 1 GPU — timed_out');
});

test('clip keeps short text and marks cut text', () => {
  assert.equal(clip('abc', 3), 'abc');
  assert.equal(clip('abcd', 3), 'abc...');
});

test('codeFence is longer than any backtick run in the text', () => {
  assert.equal(codeFence('plain'), '```');
  assert.equal(codeFence('```\ncode\n```'), '````');
  assert.equal(codeFence('a ````` b'), '``````');
});

test('inlineCode puts captured text on one line in a span no backtick inside can close', () => {
  assert.equal(inlineCode('boom'), '`boom`');
  assert.equal(inlineCode('line one\n  **line two**'), '`line one **line two**`');
  assert.equal(inlineCode('a `b` c'), '``a `b` c``');
  assert.equal(inlineCode('`edge`'), '`` `edge` ``');
  assert.equal(inlineCode(' \n '), '');
});

test('readRecords returns nothing for a missing file and flags an unparsable line', () => {
  const dir = outputs({ 'ok.jsonl': '{"status":"measured"}\nnot json\n\n' });
  assert.deepEqual(readRecords(path.join(dir, 'missing.jsonl')), []);
  assert.deepEqual(readRecords(path.join(dir, 'ok.jsonl')), [{ status: 'measured' }, { status: 'unparsable_record' }]);
});

test('describeLimitations lists only records that were not measured, with diagnostics as code', () => {
  assert.equal(describeLimitations([{ status: 'measured' }]), '');
  const text = describeLimitations([
    { status: 'measured' },
    { status: 'gpu_ineligible', details: ['T4 has compute capability 7.5', 'skipped'] },
    failure('boom'),
  ]);
  assert.match(text, /^\*\*Limitations \(not measured\):\*\*/);
  assert.match(text, /- `gpu_ineligible`: `T4 has compute capability 7\.5; skipped`\n/);
  assert.match(text, /- `worker_failed` triton 1 x 2 x 3: `boom`\n/);
  assert.doesNotMatch(text, /`measured`/);
});

test('describeLimitations lists every record in full by default, keeping a multi-line diagnostic in its list item', () => {
  const traceback = 'Traceback (most recent call last):\n  File "<module>"\n```\nRuntimeError: **boom**';
  const records = [...Array.from({ length: 24 }, () => failure('x'.repeat(4000))), failure(traceback)];
  const text = describeLimitations(records);
  assert.equal(text.match(/^- `worker_failed`/gm).length, 25);
  assert.ok(text.includes('x'.repeat(4000)));
  assert.doesNotMatch(text, /omitted|not listed/);
  assert.ok(text.includes('- `worker_failed` triton 1 x 2 x 3:\n  ````\n  Traceback (most recent call last):\n    File "<module>"\n  ```\n  RuntimeError: **boom**\n  ````\n'));
});

test('describeLimitations bounded for the comment clips diagnostics and says how many records it left out and where', () => {
  const records = Array.from({ length: 25 }, () => failure('x'.repeat(4000)));
  const text = describeLimitations(records, { maxListed: 20, messageChars: 300, multiline: false, artifact: 'the `gpu-benchmark-wide` artifact' });
  assert.equal(text.match(/^- `worker_failed`/gm).length, 20);
  assert.match(text, /- 5 more unmeasured records are not listed here; the run summary lists every one, and the `gpu-benchmark-wide` artifact holds the JSONL records\.\n/);
  assert.ok(text.length < 20 * 450);
});

test('parsePresetResults reads the benchmark matrix job names and ignores other jobs', () => {
  const jobs = [
    { name: 'gpu-benchmarks-label / gpu-benchmarks-resolve', conclusion: 'success' },
    { name: 'gpu-benchmarks-label / gpu-benchmarks-run (rfdetr)', conclusion: 'success' },
    { name: 'gpu-benchmarks-label / gpu-benchmarks-run (wide)', conclusion: 'failure' },
    { name: 'gpu-benchmarks-label / gpu-benchmarks-report', conclusion: null },
    { name: 'gpu-tests-label / gpu-tests-run', conclusion: 'success' },
    { name: 'gpu-tests-label / gpu-tests-report', conclusion: null },
  ];
  assert.deepEqual(parsePresetResults(jobs), { rfdetr: 'success', wide: 'failure' });
});

test('buildReport marks the run and each preset with its own outcome', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table', 'benchmark-wide.txt': 'table' });
  const { body } = build({ jobResult: 'failure', presetResults: { rfdetr: 'success', wide: 'failure' }, outputDir: dir });
  assert.match(body, /^## ❌ GPU benchmark results/);
  assert.match(body, /\*\*Job result:\*\* ❌ `failure` · \*\*GPU:\*\* L4/);
  assert.match(body, /### ✅ Preset `rfdetr`\n/);
  assert.match(body, /### ❌ Preset `wide` — failed\n/);
  assert.match(body, /\[Workflow run\]\(https:\/\/run\)$/);
});

test('buildReport tells a cancelled and a skipped preset apart from a failed one', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': null, 'benchmark-wide.txt': null });
  const { body } = build({ jobResult: 'cancelled', presetResults: { rfdetr: 'cancelled', wide: 'skipped' }, outputDir: dir });
  assert.match(body, /^## 🚫 GPU benchmark results/);
  assert.match(body, /### 🚫 Preset `rfdetr` — cancelled\n/);
  assert.match(body, /### ⏭️ Preset `wide` — skipped\n/);
});

test('buildReport shows a successful preset with its table and measured records as passed, with no limitations', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table', 'benchmark-rfdetr.jsonl': jsonl([measured, measured]) });
  const { body, comment } = build({ presets: ['rfdetr'], presetResults: { rfdetr: 'success' }, outputDir: dir });
  for (const text of [body, comment]) {
    assert.match(text, /^## ✅ GPU benchmark results/);
    assert.match(text, /### ✅ Preset `rfdetr`\n\n<details>\n<summary>Results table<\/summary>\n\n```\ntable\n```\n<\/details>/);
    assert.doesNotMatch(text, /Limitations|No JSONL|not found|No results/);
  }
});

test('buildReport puts the tested commit line under the job result, and nothing when there is none', () => {
  const line = '**Tested commit:** [`aaaaaaa`](https://c) · 2 commits behind the pull request head';
  const outputDir = outputs({});
  const { body, comment } = build({ commitLine: line, outputDir });
  for (const text of [body, comment]) assert.match(text, /GPU:\*\* L4\n\n\*\*Tested commit:\*\* \[`aaaaaaa`\]/);
  assert.doesNotMatch(build({ outputDir }).body, /Tested commit/);
});

test('buildReport falls back to the overall result for a preset without a job result', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table', 'benchmark-wide.txt': 'table' });
  const { body } = build({ outputDir: dir });
  assert.equal(body.match(/### ✅ Preset/g).length, 2);
});

test('buildReport says so when a failed preset produced no table and lists limitations when it did', () => {
  const dir = outputs({
    'benchmark-rfdetr.txt': 'table',
    'benchmark-rfdetr.jsonl': jsonl([{ status: 'gpu_ineligible', details: ['no GPU'] }]),
    'benchmark-wide.txt': null,
  });
  const { body } = build({ presetResults: { rfdetr: 'failure', wide: 'failure' }, outputDir: dir });
  assert.match(body, /- `gpu_ineligible`: `no GPU`/);
  assert.match(body, /### ❌ Preset `wide` — failed\n\nNo results were produced; the install step or the Modal run failed/);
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

test('buildReport still reports the JSONL records of a preset whose table is missing', () => {
  const dir = outputs({ 'benchmark-wide.jsonl': jsonl([measured, measured, failure('boom')]) });
  const { body } = build({ presets: ['wide'], presetResults: { wide: 'success' }, outputDir: dir });
  assert.match(body, /### ⚠️ Preset `wide` — results table missing\n\nThe job succeeded, but no results table was found beside its JSONL records\.\n/);
  assert.doesNotMatch(body, /download may have failed/);
  assert.match(body, /The JSONL records are available: 2 measured, 1 not measured\./);
  assert.match(body, /- `worker_failed` triton 1 x 2 x 3: `boom`/);
});

test('buildReport reports the JSONL records of a failed preset without claiming nothing was produced', () => {
  const dir = outputs({ 'benchmark-wide.jsonl': jsonl([failure('boom')]) });
  const { body } = build({ presets: ['wide'], presetResults: { wide: 'failure' }, outputDir: dir });
  assert.match(body, /### ❌ Preset `wide` — failed\n\nNo results table was produced; see the workflow logs\.\n/);
  assert.match(body, /The JSONL records are available: 0 measured, 1 not measured\./);
});

test('buildReport says the unmeasured records cannot be listed when a table has no JSONL beside it', () => {
  const dir = outputs({ 'benchmark-wide.txt': 'table' });
  const { body } = build({ presets: ['wide'], outputDir: dir });
  assert.match(body, /### ✅ Preset `wide`\n\nNo JSONL records were found, so the unmeasured records cannot be listed\./);
});

test('buildReport lists every unmeasured record in the summary and a bounded number in the comment', () => {
  const records = Array.from({ length: 25 }, (_, index) => failure(`diagnostic ${index} ${'x'.repeat(1000)}`));
  const dir = outputs({ 'benchmark-wide.txt': 'table', 'benchmark-wide.jsonl': jsonl(records) });
  const { body, comment } = build({ presets: ['wide'], outputDir: dir });
  assert.equal(body.match(/^- `worker_failed`/gm).length, 25);
  assert.ok(body.includes(`diagnostic 24 ${'x'.repeat(1000)}`));
  assert.doesNotMatch(body, /not listed here/);
  assert.equal(comment.match(/^- `worker_failed`/gm).length, 20);
  assert.match(comment, /- 5 more unmeasured records are not listed here; the run summary lists every one, and the `gpu-benchmark-wide` artifact holds the JSONL records\./);
});

test('buildReport keeps every record in the summary but clips diagnostics when the full text exceeds its limit', () => {
  const records = Array.from({ length: 300 }, (_, index) => failure(`${index}\n${'x'.repeat(3990)}`));
  const dir = outputs({ 'benchmark-wide.txt': 'table', 'benchmark-wide.jsonl': jsonl(records) });
  const { body } = build({ presets: ['wide'], outputDir: dir });
  assert.ok(Buffer.byteLength(body, 'utf8') <= SUMMARY_HARD_LIMIT_BYTES, `summary is ${Buffer.byteLength(body, 'utf8')} bytes`);
  assert.equal(body.match(/^- `worker_failed`/gm).length, 300);
  assert.match(body, /- `worker_failed` triton 1 x 2 x 3: `299 x+\.\.\.`\n/);
});

test('buildReport truncates a table only in the comment, which says where the full one is', () => {
  const dir = outputs({ 'benchmark-rfdetr.txt': 'row\n'.repeat(60000), 'benchmark-wide.txt': 'short' });
  const { body, comment } = build({ outputDir: dir });
  assert.match(comment, /\.\.\. truncated, see the workflow artifact/);
  assert.match(comment, /short\n```\n<\/details>/);
  assert.ok(body.includes('row\n'.repeat(60000)));
  assert.doesNotMatch(body, /truncated/);
});

test('buildReport fences a table with a longer fence than any it contains', () => {
  const table = 'header\n```\n</details>\n## not a heading\n';
  const { body } = build({ presets: ['wide'], outputDir: outputs({ 'benchmark-wide.txt': table }) });
  assert.ok(body.includes(`<summary>Results table</summary>\n\n\`\`\`\`\n${table}\`\`\`\`\n</details>`));
});

test('buildReport keeps captured diagnostics from adding Markdown to the comment', () => {
  const detail = '**bold**\n<details>\n- item\n`tick`';
  const dir = outputs({ 'benchmark-wide.txt': 'table', 'benchmark-wide.jsonl': jsonl([failure(detail)]) });
  const { comment } = build({ presets: ['wide'], outputDir: dir });
  assert.ok(comment.includes('- `worker_failed` triton 1 x 2 x 3: `` **bold** <details> - item `tick` ``\n'));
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

test('buildReport posts a pointer when the headings and limitations alone are too long', () => {
  const presets = Array.from({ length: 1000 }, (_, index) => `preset-${index}`);
  const { body, comment } = build({ presets, outputDir: outputs({}) });
  assert.ok(body.length > COMMENT_HARD_LIMIT);
  assert.match(comment, /too long for a comment/);
  assert.ok(comment.length < GITHUB_COMMENT_LIMIT);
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
  const dir = outputs({ 'benchmark-rfdetr.txt': 'table' });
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

test('report warns and carries on when job results or the comment are unavailable', async () => {
  const { calls, ...rest } = harness({ postFails: true });
  await report({ ...rest, env, outputDir: outputs({ 'benchmark-rfdetr.txt': 'table' }) });
  assert.equal(calls.summary.length, 1);
  assert.equal(calls.warnings.length, 2);
  assert.match(calls.warnings[0], /per-preset job results/);
  assert.match(calls.warnings[1], /pull request comment/);
});
