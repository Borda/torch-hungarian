'use strict';

// Builds the GPU benchmark report that `_modal-gpu-benchmarks.yml` writes to the run summary and,
// for the `gpu-benchmarks` label, comments on the pull request. It lives here rather than
// inline in the workflow so `gpu-benchmark-report.test.js` can run it without GitHub. The
// Markdown helpers are shared with `gpu-test-report.js`.

const fs = require('node:fs');
const path = require('node:path');

const { testedCommitLine } = require('./tested-commit.js');

// GitHub rejects a comment over 65536 characters. The tables are sized to fit the budget, and
// the hard limit is only reached when the headings and limitations alone are too long.
const COMMENT_BUDGET = 60000;
const COMMENT_HARD_LIMIT = 65000;
// GitHub drops a step summary over 1 MiB, measured in bytes, so the summary keeps a margin below it.
const SUMMARY_BUDGET = 900000;
const SUMMARY_HARD_LIMIT_BYTES = 1000000;
// Room for the `<details>` wrapper, the fences and the truncation note around each table or log.
const CODE_BLOCK_WRAPPER_CHARS = 250;
// Worker failures can carry diagnostics of several thousand characters; the full text stays in the artifact.
const CLIPPED_MESSAGE_CHARS = 300;
// The comment lists a bounded number of unmeasured records per preset with short diagnostics. The run
// summary lists every record with its full diagnostic, and clips the diagnostics only when the full
// text would exceed the summary limit.
const COMMENT_LIMITATIONS = { maxListed: 20, messageChars: CLIPPED_MESSAGE_CHARS, multiline: false };
const SUMMARY_LIMITATIONS = [
  { maxListed: Infinity, messageChars: Infinity, multiline: true },
  { maxListed: Infinity, messageChars: CLIPPED_MESSAGE_CHARS, multiline: false },
];

// Each job conclusion gets its own marker and word; only success is green.
const OUTCOMES = {
  success: { icon: '✅', label: 'succeeded' },
  failure: { icon: '❌', label: 'failed' },
  cancelled: { icon: '🚫', label: 'cancelled' },
  skipped: { icon: '⏭️', label: 'skipped' },
};
const UNKNOWN_OUTCOME = { icon: '❔', label: 'result unavailable' };
// A preset whose job succeeded but whose results are missing, for example after a failed download.
const MISSING_RESULTS = { icon: '⚠️', label: 'results missing' };

/** The marker and word for a job conclusion; a conclusion not listed, such as `timed_out`, reads as a failure. */
function outcome(result) {
  if (!result) return UNKNOWN_OUTCOME;
  return OUTCOMES[result] ?? { icon: OUTCOMES.failure.icon, label: result };
}

/** A green check only for a passing result, and a distinct marker for each other outcome. */
function icon(result) {
  return outcome(result).icon;
}

/** A heading for a job, leg or preset: its marker and title, then the outcome in words unless it succeeded. */
function heading(result, title) {
  const { icon: mark, label } = outcome(result);
  return result === 'success' ? `${mark} ${title}` : `${mark} ${title} — ${label}`;
}

function clip(text, size) {
  return text.length > size ? `${text.slice(0, size)}...` : text;
}

/** The longest run of backticks in the text; a fence or code span must be longer to hold it. */
function longestBacktickRun(text) {
  let longest = 0;
  for (const run of text.match(/`+/g) ?? []) longest = Math.max(longest, run.length);
  return longest;
}

/** A fence that no line of the text can close, so captured output cannot end the code block early. */
function codeFence(text) {
  return '`'.repeat(Math.max(3, longestBacktickRun(text) + 1));
}

/** Captured text as a one-line code span, so it can neither add Markdown nor break the list it sits in. */
function inlineCode(text) {
  const flat = text.replace(/\s+/g, ' ').trim();
  if (!flat) return '';
  const ticks = '`'.repeat(longestBacktickRun(flat) + 1);
  // CommonMark strips one space from each end, which lets a span start or end with a backtick.
  const pad = flat.startsWith('`') || flat.endsWith('`') ? ' ' : '';
  return `${ticks}${pad}${flat}${pad}${ticks}`;
}

/** A collapsed code block with the start of `text`, cut at `limit` characters with `truncatedNote` after the cut. */
function collapsedCode({ summary, text, limit, truncatedNote }) {
  let shown = text.substring(0, limit);
  if (text.length > limit) {
    shown += `\n${truncatedNote}\n`;
  } else if (!shown.endsWith('\n')) {
    // The closing fence must start its own line, or the text swallows it.
    shown += '\n';
  }
  const fence = codeFence(shown);
  return `<details>\n<summary>${summary}</summary>\n\n${fence}\n${shown}${fence}\n</details>\n\n`;
}

/**
 * Join the head, each section's body and collapsed text, and the link.
 *
 * The collapsed texts share what is left of `budget` after everything else, so no mix of long texts
 * can push the result past it. A section whose `text` is null has no collapsed block.
 */
function assembleReport({ head, sections, link, budget, summary, truncatedNote }) {
  const withText = sections.filter(section => section.text !== null);
  const fixed = head.length + link.length + sections.reduce((sum, section) => sum + section.body.length, 0);
  const limit = Math.max(0, Math.floor((budget - fixed - withText.length * CODE_BLOCK_WRAPPER_CHARS) / (withText.length || 1)));
  let body = head;
  for (const section of sections) {
    body += section.body;
    if (section.text !== null) body += collapsedCode({ summary, text: section.text, limit, truncatedNote });
  }
  return body + link;
}

/** Read a file, or null when it does not exist. */
function readTextIfPresent(file) {
  try {
    return fs.readFileSync(file, 'utf8');
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

/** Read one JSONL file; a missing file is no records and an unparsable line is a record that says so. */
function readRecords(file) {
  return parseRecords(readTextIfPresent(file) ?? '');
}

function parseRecords(text) {
  return text
    .split('\n')
    .filter(Boolean)
    .map(line => {
      try {
        return JSON.parse(line);
      } catch {
        return { status: 'unparsable_record' };
      }
    });
}

/** The diagnostic as a code span on the record's line, or as a code block under it when it spans several lines. */
function formatMessage(message, multiline) {
  if (!multiline || !message.includes('\n')) return `: ${inlineCode(message)}`;
  const block = message.endsWith('\n') ? message : `${message}\n`;
  const fence = codeFence(block);
  // Indented to the list item's content, so the block stays inside the item.
  return `:\n${`${fence}\n${block}${fence}`.replace(/^/gm, '  ')}`;
}

/** One list line for a record that is not a measurement. */
function describeRecord(record, { messageChars, multiline }) {
  const dims = record.shape || {};
  const shape = dims.batch != null ? ` ${dims.batch} x ${dims.workers} x ${dims.tasks}` : '';
  const detail = record.detail || (Array.isArray(record.details) ? record.details.join('; ') : '');
  const message = String(detail).trim() ? formatMessage(clip(String(detail), messageChars), multiline) : '';
  return `- ${inlineCode(String(record.status))}${record.backend ? ` ${record.backend}` : ''}${shape}${message}\n`;
}

/**
 * List every record that is not a measurement, such as a GPU below the supported compute capability.
 *
 * With no options every record is listed with its full diagnostic. `maxListed` and `messageChars`
 * bound the list for the pull request comment, which then says how many records it left out and
 * where to find them; `artifact` names the artifact holding the JSONL.
 */
function describeLimitations(records, { maxListed = Infinity, messageChars = Infinity, multiline = true, artifact = 'the workflow artifact' } = {}) {
  const problems = records.filter(record => record.status !== 'measured');
  if (!problems.length) return '';

  let text = '**Limitations (not measured):**\n\n';
  for (const record of problems.slice(0, maxListed)) text += describeRecord(record, { messageChars, multiline });
  const omitted = problems.length - Math.min(problems.length, maxListed);
  if (omitted) {
    text += `- ${omitted} more unmeasured ${omitted === 1 ? 'record is' : 'records are'} not listed here; the run summary lists every one, and ${artifact} holds the JSONL records.\n`;
  }
  return `${text}\n`;
}

/** Map each preset to the conclusion of its own matrix job, which `needs` only reports as one result. */
function parsePresetResults(jobs) {
  const results = {};
  for (const job of jobs) {
    // A caller job prefixes the reusable workflow's job names, as in `gpu-benchmarks-label / gpu-benchmarks-run (wide)`.
    const match = /\/ gpu-benchmarks-run \((.+)\)$/.exec(job.name);
    if (match) results[match[1]] = job.conclusion;
  }
  return results;
}

async function readPresetResults({ github, context, core }) {
  try {
    const { data } = await github.rest.actions.listJobsForWorkflowRun({
      owner: context.repo.owner,
      repo: context.repo.repo,
      run_id: context.runId,
      per_page: 100,
    });
    return parsePresetResults(data.jobs);
  } catch (error) {
    core.warning(`Could not read the per-preset job results: ${error.message}`);
    return {};
  }
}

/** What the run left for one preset: its job result, its table and its JSONL records, each null when missing. */
function readPreset({ preset, result, outputDir }) {
  const jsonl = readTextIfPresent(path.join(outputDir, `benchmark-${preset}.jsonl`));
  return {
    preset,
    result,
    table: readTextIfPresent(path.join(outputDir, `benchmark-${preset}.txt`)),
    records: jsonl === null ? null : parseRecords(jsonl),
  };
}

/** What to say about a preset without a results table, depending on its job result and whether its JSONL exists. */
function missingTableText(result, hasRecords) {
  if (result === 'success') {
    return hasRecords
      ? 'The job succeeded, but no results table was found beside its JSONL records.'
      : 'The job succeeded, but neither its results table nor its JSONL records were found; the artifact download may have failed, see the workflow logs.';
  }
  return hasRecords
    ? 'No results table was produced; see the workflow logs.'
    : 'No results were produced; the install step or the Modal run failed, see the workflow logs.';
}

/** The heading and text of a preset without a results table; it never reads as passed, even when its job did. */
function describeMissingTable({ preset, result, records }, limits) {
  const title = `Preset \`${preset}\``;
  const hasRecords = records !== null;
  const label = hasRecords ? 'results table missing' : MISSING_RESULTS.label;
  const top = result === 'success' ? `${MISSING_RESULTS.icon} ${title} — ${label}` : heading(result, title);
  let body = `### ${top}\n\n${missingTableText(result, hasRecords)}\n\n`;
  if (hasRecords) {
    const measured = records.filter(record => record.status === 'measured').length;
    body += `The JSONL records are available: ${measured} measured, ${records.length - measured} not measured.\n\n`;
    body += describeLimitations(records, { ...limits, artifact: `the \`gpu-benchmark-${preset}\` artifact` });
  }
  return body;
}

/** One preset's heading and limitations under the given list bounds, and its table when the run produced one. */
function buildSection(preset, limits) {
  if (preset.table === null) return { body: describeMissingTable(preset, limits), text: null };
  let body = `### ${heading(preset.result, `Preset \`${preset.preset}\``)}\n\n`;
  if (preset.records === null) {
    body += 'No JSONL records were found, so the unmeasured records cannot be listed.\n\n';
  } else {
    body += describeLimitations(preset.records, { ...limits, artifact: `the \`gpu-benchmark-${preset.preset}\` artifact` });
  }
  return { body, text: preset.table };
}

/** The report text for one destination, with its own size budget and limits on the limitations list. */
function renderReport({ head, presets, link, budget, limits }) {
  return assembleReport({
    head,
    sections: presets.map(preset => buildSection(preset, limits)),
    link,
    budget,
    summary: 'Results table',
    truncatedNote: '... truncated, see the workflow artifact for the full table and JSONL records',
  });
}

/**
 * Build the run summary (`body`) and the pull request comment (`comment`).
 *
 * The run summary lists every unmeasured record and takes the tables with its own, much larger, size
 * budget. The comment lists a bounded number of records per preset and shares the rest of its budget
 * among the tables. Each falls back to a pointer only if it is still over its limit.
 */
function buildReport({ presets, jobResult, gpu, presetResults = {}, outputDir, runUrl, commitLine = '' }) {
  const read = presets.map(preset => readPreset({ preset, result: presetResults[preset] ?? jobResult, outputDir }));
  // A run whose job passed but left a preset without results is not shown as green either.
  const missing = jobResult === 'success' && read.some(preset => preset.table === null);
  const commit = commitLine ? `${commitLine}\n\n` : '';
  const head = `## ${missing ? MISSING_RESULTS.icon : icon(jobResult)} GPU benchmark results\n\n**Job result:** ${icon(jobResult)} \`${jobResult}\` · **GPU:** ${gpu}\n\n${commit}`;
  const link = `[Workflow run](${runUrl})`;

  const body =
    SUMMARY_LIMITATIONS.map(limits => renderReport({ head, presets: read, link, budget: SUMMARY_BUDGET, limits })).find(
      text => Buffer.byteLength(text, 'utf8') <= SUMMARY_HARD_LIMIT_BYTES,
    ) ?? `${head}The report is too large for the run summary; see the workflow artifacts.\n\n${link}`;
  const fullComment = renderReport({ head, presets: read, link, budget: COMMENT_BUDGET, limits: COMMENT_LIMITATIONS });
  const comment =
    fullComment.length <= COMMENT_HARD_LIMIT
      ? fullComment
      : `${head}The report is too long for a comment; see the run summary and the workflow artifacts.\n\n${link}`;
  return { body, comment };
}

/** Entry point for `actions/github-script`: write the run summary and, on a pull request, the comment. */
async function report({ github, context, core, env = process.env, outputDir = 'test-outputs' }) {
  const { body, comment } = buildReport({
    presets: JSON.parse(env.PRESETS),
    jobResult: env.JOB_RESULT,
    gpu: env.GPU,
    presetResults: await readPresetResults({ github, context, core }),
    commitLine: await testedCommitLine({ github, context, sha: env.TESTED_SHA }),
    outputDir,
    runUrl: `${context.payload.repository.html_url}/actions/runs/${context.runId}`,
  });

  await core.summary.addRaw(body).write();
  if (!context.payload.pull_request) return;
  try {
    await github.rest.issues.createComment({
      owner: context.repo.owner,
      repo: context.repo.repo,
      issue_number: context.payload.pull_request.number,
      body: comment,
    });
  } catch (error) {
    core.warning(`Could not post the pull request comment: ${error.message}`);
  }
}

module.exports = {
  assembleReport,
  buildReport,
  clip,
  codeFence,
  describeLimitations,
  heading,
  icon,
  inlineCode,
  parsePresetResults,
  readRecords,
  readTextIfPresent,
  report,
  COMMENT_HARD_LIMIT,
  SUMMARY_HARD_LIMIT_BYTES,
};
