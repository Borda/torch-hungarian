'use strict';

// Builds the benchmark run summary and pull request comment. The GPU test reporter shares its Markdown helpers.

const fs = require('node:fs');
const path = require('node:path');

// Size the summary and comment alike, using UTF-8 bytes to stay below GitHub's 65536-character comment limit.
const COMMENT_BUDGET = 60000;
const COMMENT_HARD_LIMIT = 65000;
// Room for the details wrapper, fences and truncation note around each table or log.
const CODE_BLOCK_WRAPPER_BYTES = 250;
const CLIPPED_MESSAGE_CHARS = 300;
const MAX_UNMEASURED_RECORDS = 20;

// Each job conclusion gets its own marker and word; only success is green.
const OUTCOMES = {
  success: { icon: '✅', label: 'succeeded' },
  failure: { icon: '❌', label: 'failed' },
  cancelled: { icon: '🚫', label: 'cancelled' },
  skipped: { icon: '⏭️', label: 'skipped' },
};
const UNKNOWN_OUTCOME = { icon: '❔', label: 'result unavailable' };
// A job that succeeded but left no usable results, for example after a failed download.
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

/** Text cut to `size` characters with `...` after a cut; a cut never splits a surrogate pair. */
function clip(text, size) {
  if (text.length <= size) return text;
  const end = /[\uD800-\uDBFF]/.test(text[size - 1] ?? '') ? size - 1 : size;
  return `${text.slice(0, end)}...`;
}

/** The size of the text in UTF-8 bytes, the unit of every report limit. */
function byteSize(text) {
  return Buffer.byteLength(text, 'utf8');
}

/** The longest start of the text that fits in `limit` UTF-8 bytes, cut between characters. */
function cutToBytes(text, limit) {
  const bytes = Buffer.from(text, 'utf8');
  if (bytes.length <= limit) return text;
  let end = Math.max(0, limit);
  // A continuation byte, `10xxxxxx`, sits inside a character, so the cut moves back to the character's start.
  while (end > 0 && (bytes[end] & 0xc0) === 0x80) end -= 1;
  return bytes.subarray(0, end).toString('utf8');
}

/** Keep captured text within a one-line Markdown code span. */
function inlineCode(text) {
  const flat = text.replace(/\s+/g, ' ').replace(/`/g, "'").trim();
  return flat ? `\`${flat}\`` : '';
}

/** A collapsed code block with the start of `text`, cut to fit `limit` bytes with `truncatedNote` after the cut. */
function collapsedCode({ summary, text, limit, truncatedNote }) {
  const safe = text.replace(/`{3,}/g, "'''");
  const shown = cutToBytes(safe, limit);
  const newline = shown.endsWith('\n') ? '' : '\n';
  const note = shown.length < safe.length ? `${truncatedNote}\n` : '';
  const fence = '````';
  return `<details>\n<summary>${summary}</summary>\n\n${fence}\n${shown}${newline}${note}${fence}\n</details>\n\n`;
}

/**
 * Join the head, each section's body and collapsed text, and the link.
 *
 * Tables and logs share the byte budget left after headings, diagnostics and wrappers.
 */
function assembleReport({ head, sections, link, budget, summary, truncatedNote }) {
  const withText = sections.filter(section => section.text !== null);
  const fixed = byteSize(head) + byteSize(link) + sections.reduce((sum, section) => sum + byteSize(section.body), 0);
  const limit = Math.max(0, Math.floor((budget - fixed - withText.length * CODE_BLOCK_WRAPPER_BYTES) / (withText.length || 1)));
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

/** Read the workload's JSONL, counting unreadable rows as unmeasured. */
function parseRecords(text) {
  return text
    .split('\n')
    .filter(line => line.trim())
    .map(line => {
      try {
        const record = JSON.parse(line);
        if (typeof record?.status === 'string' && record.status) return record;
      } catch {
        // A broken JSON line cannot count as a measurement.
      }
      return { status: 'unparsable_record' };
    });
}

/** Show up to 20 unmeasured records and point to the full JSONL. */
function describeLimitations(records, preset) {
  const problems = records.filter(record => record.status !== 'measured');
  if (!problems.length) return '';

  let text = '**Limitations (not measured):**\n\n';
  for (const record of problems.slice(0, MAX_UNMEASURED_RECORDS)) {
    const status = inlineCode(clip(record.status.trim() || 'unknown', CLIPPED_MESSAGE_CHARS));
    const backend = typeof record.backend === 'string' ? ` ${inlineCode(clip(record.backend, CLIPPED_MESSAGE_CHARS))}` : '';
    const shape = record.shape ? ` ${record.shape.batch} x ${record.shape.workers} x ${record.shape.tasks}` : '';
    // Benchmark failures use detail, while runner and A/B failures use details.
    let detail = typeof record.detail === 'string' ? record.detail.trim() : '';
    if (!detail && Array.isArray(record.details)) {
      detail = record.details.filter(item => typeof item === 'string').join('; ');
    }
    const message = inlineCode(clip(detail, CLIPPED_MESSAGE_CHARS));
    text += `- ${status}${backend}${shape}${message ? `: ${message}` : ''}\n`;
  }
  const omitted = problems.length - MAX_UNMEASURED_RECORDS;
  if (omitted > 0) text += `\n${omitted} more unmeasured ${omitted === 1 ? 'record' : 'records'}.\n`;
  return `${text}\nFull JSONL records are in the \`gpu-benchmark-${preset}\` artifact.\n\n`;
}

/** Read the matrix job conclusions, keyed by the leg or preset captured from each job name. */
async function readJobResults({ github, context, core }, pattern) {
  try {
    const { data } = await github.rest.actions.listJobsForWorkflowRun({
      owner: context.repo.owner,
      repo: context.repo.repo,
      run_id: context.runId,
      per_page: 100,
    });
    const results = {};
    for (const job of data.jobs) {
      const match = pattern.exec(job.name);
      if (match) results[match[1]] = job.conclusion;
    }
    return results;
  } catch (error) {
    core.warning(`Could not read the matrix job results: ${error.message}`);
    return {};
  }
}

/** What the run left for one preset: its job result, its table and its JSONL records; a blank table counts as missing. */
function readPreset({ preset, result, outputDir }) {
  const jsonl = readTextIfPresent(path.join(outputDir, `benchmark-${preset}.jsonl`));
  const table = readTextIfPresent(path.join(outputDir, `benchmark-${preset}.txt`));
  return {
    preset,
    result,
    table: table?.trim() ? table : null,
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

/** Whether a preset left no usable evidence: its results table is missing, or its JSONL holds no measured record. */
function lacksResults({ table, records }) {
  return table === null || !records?.some(record => record.status === 'measured');
}

/** A heading that never shows a green check for a successful job without usable results. */
function missingHeading(result, title, label) {
  return result === 'success' ? `${MISSING_RESULTS.icon} ${title} — ${label}` : heading(result, title);
}

/** The heading and text of a preset without a results table; it never reads as passed, even when its job did. */
function describeMissingTable({ preset, result, records }) {
  const title = `Preset \`${preset}\``;
  const hasRecords = Boolean(records?.length);
  const top = missingHeading(result, title, hasRecords ? 'results table missing' : MISSING_RESULTS.label);
  let body = `### ${top}\n\n${missingTableText(result, hasRecords)}\n\n`;
  if (hasRecords) {
    const measured = records.filter(record => record.status === 'measured').length;
    body += `The JSONL records are available: ${measured} measured, ${records.length - measured} not measured.\n\n`;
    body += describeLimitations(records, preset);
  }
  return body;
}

/** Render the preset's evidence and job conclusion together. */
function buildSection(preset) {
  if (preset.table === null) return { body: describeMissingTable(preset), text: null };
  const title = `Preset \`${preset.preset}\``;
  if (!preset.records?.length) {
    const top = missingHeading(preset.result, title, 'JSONL records missing');
    return { body: `### ${top}\n\nNo JSONL records were found, so the unmeasured records cannot be listed.\n\n`, text: preset.table };
  }
  const limitations = describeLimitations(preset.records, preset.preset);
  const body = lacksResults(preset)
    ? `### ${missingHeading(preset.result, title, 'no measured record')}\n\nThe JSONL holds no measured record.\n\n${limitations}`
    : `### ${heading(preset.result, title)}\n\n${limitations}`;
  return { body, text: preset.table };
}

/** Build the same bounded report for the run summary and pull request. */
function buildReport({ presets, jobResult, gpu, presetResults = {}, outputDir, runUrl, commitLine = '' }) {
  const read = presets.map(preset => readPreset({ preset, result: presetResults[preset] ?? jobResult, outputDir }));
  // A run whose job passed but left a preset without results is not shown as green either.
  const missing = jobResult === 'success' && read.some(lacksResults);
  const commit = commitLine ? `${commitLine}\n\n` : '';
  const head = `## ${missing ? MISSING_RESULTS.icon : icon(jobResult)} GPU benchmark results\n\n**Job result:** ${icon(jobResult)} \`${jobResult}\` · **GPU:** ${gpu}\n\n${commit}`;
  const link = `[Workflow run](${runUrl})`;

  const text = assembleReport({
    head,
    sections: read.map(buildSection),
    link,
    budget: COMMENT_BUDGET,
    summary: 'Results table',
    truncatedNote: '... truncated, see the workflow artifact for the full table and JSONL records',
  });
  return byteSize(text) <= COMMENT_HARD_LIMIT
    ? text
    : `${head}The report is too long to display. See the workflow artifacts.\n\n${link}`;
}

/** Entry point for `actions/github-script`: write the run summary and, on a pull request, the comment. */
async function report({ github, context, core, env = process.env, outputDir = 'test-outputs' }) {
  const { TESTED_SHA: sha } = env;
  const repoUrl = context.payload.repository.html_url;
  const body = buildReport({
    presets: JSON.parse(env.PRESETS),
    jobResult: env.JOB_RESULT,
    gpu: env.GPU,
    presetResults: await readJobResults({ github, context, core }, /\/ gpu-benchmarks-run \((.+)\)$/),
    commitLine: sha ? `**Tested commit:** [\`${sha.slice(0, 7)}\`](${repoUrl}/commit/${sha})` : '**Tested commit:** unknown',
    outputDir,
    runUrl: `${repoUrl}/actions/runs/${context.runId}`,
  });

  await core.summary.addRaw(body).write();
  if (!context.payload.pull_request) return;
  try {
    await github.rest.issues.createComment({
      owner: context.repo.owner,
      repo: context.repo.repo,
      issue_number: context.payload.pull_request.number,
      body,
    });
  } catch (error) {
    core.warning(`Could not post the pull request comment: ${error.message}`);
  }
}

module.exports = {
  assembleReport,
  buildReport,
  byteSize,
  clip,
  heading,
  icon,
  inlineCode,
  missingHeading,
  readJobResults,
  readTextIfPresent,
  report,
  MISSING_RESULTS,
};
