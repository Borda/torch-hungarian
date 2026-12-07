'use strict';

// Builds the GPU benchmark report that `_modal-gpu-benchmarks.yml` writes to the run summary and,
// for the `gpu-benchmarks` label, comments on the pull request. It lives here rather than
// inline in the workflow so `gpu-benchmark-report.test.js` can run it without GitHub. The
// Markdown helpers are shared with `gpu-test-report.js`.

const fs = require('node:fs');
const path = require('node:path');

const { testedCommitLine } = require('./tested-commit.js');

// GitHub rejects a comment over 65536 characters and drops a step summary over 1 MiB. Every size here is
// counted in UTF-8 bytes, which are never fewer than characters, so wide characters cannot push a report
// past either limit. The tables are sized to fit the budget, and the hard limit is only reached when the
// headings and limitations alone are too long.
const COMMENT_BUDGET = 60000;
const COMMENT_HARD_LIMIT = 65000;
const SUMMARY_BUDGET = 900000;
const SUMMARY_HARD_LIMIT_BYTES = 1000000;
// Room for the `<details>` wrapper, three-backtick fences and the truncation note around each table or log.
const CODE_BLOCK_WRAPPER_BYTES = 250;
// Worker failures can carry diagnostics of several thousand characters; the full text stays in the artifact.
const CLIPPED_MESSAGE_CHARS = 300;
// The comment lists a bounded number of unmeasured records per preset with short diagnostics. The run
// summary lists every record with its full diagnostic, clips each status and diagnostic when the full
// text would exceed the summary's hard limit, and when even the clipped list is too large lists at most
// `SUMMARY_CAPPED_RECORDS` clipped records per preset.
const SUMMARY_CAPPED_RECORDS = 100;
const COMMENT_LIMITATIONS = { maxListed: 20, messageChars: CLIPPED_MESSAGE_CHARS, multiline: false };
const CLIPPED_LIMITATIONS = { maxListed: Infinity, messageChars: CLIPPED_MESSAGE_CHARS, multiline: false };
// The levels of detail of the run summary, most detailed first. The last one may let its tables fill the
// summary up to the hard limit, since nothing shorter follows it but a pointer to the artifacts.
const SUMMARY_LEVELS = [
  { limits: { maxListed: Infinity, messageChars: Infinity, multiline: true }, budget: SUMMARY_BUDGET, listsAll: true },
  { limits: CLIPPED_LIMITATIONS, budget: SUMMARY_BUDGET, listsAll: true },
  { limits: { ...CLIPPED_LIMITATIONS, maxListed: SUMMARY_CAPPED_RECORDS }, budget: SUMMARY_HARD_LIMIT_BYTES, listsAll: false },
];

// A JSONL line that is not an object with a nonempty string `status` stands for this record.
const UNPARSABLE_RECORD = 'unparsable_record';
// A backend is a lane name such as `public_cuda` or `public_cuda/triton`; other text is left out of the report.
const BACKEND_NAME = /^[A-Za-z0-9_./-]{1,64}$/;
const SHAPE_DIMENSIONS = ['batch', 'workers', 'tasks'];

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

/** The longest run of backticks in the text; a fence or code span must be longer to hold it. */
function longestBacktickRun(text) {
  let longest = 0;
  for (const run of text.match(/`+/g) ?? []) longest = Math.max(longest, run.length);
  return longest;
}

/** Cap captured runs at 16 backticks plus an ellipsis so Markdown accepts the resulting delimiters. */
function shortenBacktickRuns(text) {
  return text.replace(/`{17,}/g, `${'`'.repeat(16)}…`);
}

/** A fence of 3 to 17 backticks for shortened text, longer than any run that could close it. */
function codeFence(text) {
  return '`'.repeat(Math.max(3, longestBacktickRun(text) + 1));
}

/** A one-line code span with at most 17 delimiter backticks, so the renderer keeps captured Markdown literal. */
function inlineCode(text) {
  const flat = shortenBacktickRuns(text).replace(/\s+/g, ' ').trim();
  if (!flat) return '';
  const ticks = '`'.repeat(longestBacktickRun(flat) + 1);
  // CommonMark strips one space from each end, which lets a span start or end with a backtick.
  const pad = flat.startsWith('`') || flat.endsWith('`') ? ' ' : '';
  return `${ticks}${pad}${flat}${pad}${ticks}`;
}

/**
 * The longest start of the shortened text that fits `limit` bytes together with the fence it needs.
 *
 * A fence has at least three backticks and one more than the longest run it encloses. The wrapper around a
 * block already reserves two three-backtick fences, so only what a longer pair adds comes out of the limit,
 * and only a run inside the kept start lengthens them.
 */
function fencedPrefix(text, limit) {
  const shortened = shortenBacktickRuns(text);
  const fits = prefix => byteSize(prefix) + 2 * Math.max(0, longestBacktickRun(prefix) - 2) <= limit;
  const whole = cutToBytes(shortened, limit);
  if (fits(whole)) return whole;
  let low = 0;
  let high = limit;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (fits(cutToBytes(shortened, middle))) low = middle;
    else high = middle - 1;
  }
  return cutToBytes(shortened, low);
}

/** A collapsed code block with the start of `text`, cut to fit `limit` bytes with `truncatedNote` after the cut. */
function collapsedCode({ summary, text, limit, truncatedNote }) {
  let shown = fencedPrefix(text, limit);
  if (shown.length < shortenBacktickRuns(text).length) {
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
 * The collapsed texts share what is left of `budget` bytes after everything else, so no mix of long texts
 * can push the result past it. A section whose `text` is null has no collapsed block.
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

/** Read one JSONL file; a missing file is no records, and a line that is not a JSON record is a record that says so. */
function readRecords(file) {
  return parseRecords(readTextIfPresent(file) ?? '');
}

function parseRecords(text) {
  return text
    .split('\n')
    .filter(line => line.trim())
    .map(line => {
      try {
        return toRecord(JSON.parse(line));
      } catch {
        return { status: UNPARSABLE_RECORD };
      }
    });
}

/** The shape as three whole numbers, or null when any dimension is missing or not one. */
function recordShape(shape) {
  if (shape === null || typeof shape !== 'object') return null;
  if (!SHAPE_DIMENSIONS.every(key => Number.isSafeInteger(shape[key]) && shape[key] >= 0)) return null;
  return { batch: shape.batch, workers: shape.workers, tasks: shape.tasks };
}

/** The diagnostic text: `detail` when it is a non-blank string, else the strings of `details` joined. */
function recordDetail({ detail, details }) {
  if (typeof detail === 'string' && detail.trim()) return detail;
  return Array.isArray(details) ? details.filter(item => typeof item === 'string').join('; ') : '';
}

/**
 * The record a parsed JSON value stands for, holding only the fields the report shows in their expected form.
 *
 * A value that is not an object with a nonempty string `status` is an unparsable record. A backend that is
 * not a lane name, a shape that is not three whole numbers and a diagnostic that is not text are left out.
 * Reading a record again returns it unchanged.
 */
function toRecord(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return { status: UNPARSABLE_RECORD };
  if (typeof value.status !== 'string' || !value.status) return { status: UNPARSABLE_RECORD };
  const record = { status: value.status };
  if (typeof value.backend === 'string' && BACKEND_NAME.test(value.backend)) record.backend = value.backend;
  const shape = recordShape(value.shape);
  if (shape) record.shape = shape;
  const detail = recordDetail(value);
  if (detail.trim()) record.detail = detail;
  return record;
}

/** The diagnostic as a code span on the record's line, or as a code block under it when it spans several lines. */
function formatMessage(message, multiline, messageChars) {
  const clipped = clip(shortenBacktickRuns(message), messageChars);
  // Markdown ends a line at CRLF or a lone CR too, and the indent below must see each of them as one line end.
  const lines = clipped.replace(/\r\n?/g, '\n');
  if (!multiline || !lines.includes('\n')) return `: ${inlineCode(lines)}`;
  const block = lines.endsWith('\n') ? lines : `${lines}\n`;
  const fence = codeFence(block);
  // Indented to the list item's content, so the block stays inside the item.
  return `:\n  ${`${fence}\n${block}${fence}`.replace(/\n/g, '\n  ')}`;
}

/** One list line for a record, read by `toRecord`, that is not a measurement. */
function describeRecord(record, { messageChars, multiline }) {
  const shape = record.shape ? ` ${record.shape.batch} x ${record.shape.workers} x ${record.shape.tasks}` : '';
  const message = record.detail ? formatMessage(record.detail, multiline, messageChars) : '';
  // A nonempty span keeps the list item's content at a two-space indent.
  const status = record.status.trim() ? inlineCode(clip(shortenBacktickRuns(record.status), messageChars)) : '`unknown`';
  return `- ${status}${record.backend ? ` ${inlineCode(record.backend)}` : ''}${shape}${message}\n`;
}

/** The line saying how many records a bounded list left out, and where the complete list is. */
function omissionNote(omitted, { artifact, summaryListsAll }) {
  const where = summaryListsAll
    ? `the run summary lists every one, and ${artifact} holds the JSONL records`
    : `${artifact} holds every JSONL record`;
  return `- ${omitted} more unmeasured ${omitted === 1 ? 'record is' : 'records are'} not listed here; ${where}.\n`;
}

/**
 * List every record that is not a measurement, such as a GPU below the supported compute capability.
 *
 * With no options every record is listed with its full diagnostic. `maxListed` and `messageChars`
 * bound the list, which then says how many records it left out and where to find them: `artifact`
 * names the artifact holding the JSONL, and `summaryListsAll` says the run summary lists every record,
 * which only a bounded list outside the run summary may claim.
 */
function describeLimitations(
  records,
  { maxListed = Infinity, messageChars = Infinity, multiline = true, artifact = 'the workflow artifact', summaryListsAll = false } = {},
) {
  const problems = records.map(toRecord).filter(record => record.status !== 'measured');
  if (!problems.length) return '';

  let text = '**Limitations (not measured):**\n\n';
  for (const record of problems.slice(0, maxListed)) text += describeRecord(record, { messageChars, multiline });
  const omitted = problems.length - Math.min(problems.length, maxListed);
  if (omitted) text += omissionNote(omitted, { artifact, summaryListsAll });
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

/** What the run left for one preset: its job result, its table and its JSONL records; a blank table counts as missing. */
function readPreset({ preset, result, outputDir }) {
  const jsonl = readTextIfPresent(path.join(outputDir, `benchmark-${preset}.jsonl`));
  const table = readTextIfPresent(path.join(outputDir, `benchmark-${preset}.txt`));
  const content = table?.trim();
  // Earlier workload revisions wrote a device heading and a placeholder instead of omitting the table.
  const placeholder = /^(?:GPU: [^\r\n]+\r?\n\r?\n)?(?:The benchmark printed no results table|The comparison printed no table); see the run log\.$/;
  return {
    preset,
    result,
    table: content && !placeholder.test(content) ? table : null,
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
function describeMissingTable({ preset, result, records }, limits) {
  const title = `Preset \`${preset}\``;
  const hasRecords = Boolean(records?.length);
  const top = missingHeading(result, title, hasRecords ? 'results table missing' : MISSING_RESULTS.label);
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
  const title = `Preset \`${preset.preset}\``;
  if (!preset.records?.length) {
    const top = missingHeading(preset.result, title, 'JSONL records missing');
    return { body: `### ${top}\n\nNo JSONL records were found, so the unmeasured records cannot be listed.\n\n`, text: preset.table };
  }
  const limitations = describeLimitations(preset.records, { ...limits, artifact: `the \`gpu-benchmark-${preset.preset}\` artifact` });
  const body = lacksResults(preset)
    ? `### ${missingHeading(preset.result, title, 'no measured record')}\n\nThe JSONL holds no measured record.\n\n${limitations}`
    : `### ${heading(preset.result, title)}\n\n${limitations}`;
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
 * The run summary at the first level of detail that fits its byte limit.
 *
 * Returns the text, whether it lists every unmeasured record, and whether it lists none at all.
 */
function renderSummary({ head, presets, link }) {
  for (const { limits, budget, listsAll } of SUMMARY_LEVELS) {
    const text = renderReport({ head, presets, link, budget, limits });
    if (byteSize(text) <= SUMMARY_HARD_LIMIT_BYTES) return { text, listsAll, listsNone: false };
  }
  return { text: `${head}The report is too large for the run summary; see the workflow artifacts.\n\n${link}`, listsAll: false, listsNone: true };
}

/** Where a comment too long to post sends its reader, claiming no more of the run summary than it holds. */
function elsewhereText({ listsAll, listsNone }) {
  if (listsNone) return 'the workflow artifacts';
  if (listsAll) return 'the run summary and the workflow artifacts';
  return 'the run summary, which lists only part of the unmeasured records, and the workflow artifacts';
}

/**
 * Build the run summary (`body`) and the pull request comment (`comment`).
 *
 * The run summary takes the tables with its own, much larger, size budget, and lists the unmeasured
 * records in full while that fits its byte limit, then clipped, then a capped number per preset. The
 * comment lists a bounded number of records per preset and shares the rest of its budget among the
 * tables. Each falls back to a pointer only when nothing else fits its limit, and the comment sends
 * readers to the run summary for records only when the summary lists some.
 */
function buildReport({ presets, jobResult, gpu, presetResults = {}, outputDir, runUrl, commitLine = '' }) {
  const read = presets.map(preset => readPreset({ preset, result: presetResults[preset] ?? jobResult, outputDir }));
  // A run whose job passed but left a preset without results is not shown as green either.
  const missing = jobResult === 'success' && read.some(lacksResults);
  const commit = commitLine ? `${commitLine}\n\n` : '';
  const head = `## ${missing ? MISSING_RESULTS.icon : icon(jobResult)} GPU benchmark results\n\n**Job result:** ${icon(jobResult)} \`${jobResult}\` · **GPU:** ${gpu}\n\n${commit}`;
  const link = `[Workflow run](${runUrl})`;

  const summary = renderSummary({ head, presets: read, link });
  const limits = { ...COMMENT_LIMITATIONS, summaryListsAll: summary.listsAll };
  const fullComment = renderReport({ head, presets: read, link, budget: COMMENT_BUDGET, limits });
  const comment =
    byteSize(fullComment) <= COMMENT_HARD_LIMIT
      ? fullComment
      : `${head}The report is too long for a comment; see ${elsewhereText(summary)}.\n\n${link}`;
  return { body: summary.text, comment };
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
  byteSize,
  clip,
  codeFence,
  describeLimitations,
  fencedPrefix,
  heading,
  icon,
  inlineCode,
  missingHeading,
  parsePresetResults,
  readRecords,
  readTextIfPresent,
  report,
  MISSING_RESULTS,
  COMMENT_HARD_LIMIT,
  SUMMARY_HARD_LIMIT_BYTES,
};
