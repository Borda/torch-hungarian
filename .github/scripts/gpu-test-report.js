'use strict';

// Builds the pull request comment for the GPU test run: one section per device-count leg, each with
// its own result, pytest summary line and log. `_modal-gpu-tests.yml` calls `report`; it lives here
// rather than inline in the workflow so `gpu-test-report.test.js` can run it without GitHub.

const path = require('node:path');

const {
  assembleReport,
  byteSize,
  clip,
  heading,
  icon,
  inlineCode,
  missingHeading,
  readTextIfPresent,
  MISSING_RESULTS,
} = require('./gpu-benchmark-report.js');
const { testedCommitLine } = require('./tested-commit.js');

// GitHub rejects a comment over 65536 characters. The logs share what the headings leave of the
// budget, counted in UTF-8 bytes as in `gpu-benchmark-report.js`, and the hard limit is only reached
// when the headings alone are too long.
const COMMENT_BUDGET = 60000;
const COMMENT_HARD_LIMIT = 65000;
// A leg's job is named `gpu-tests-run (<devices> GPU)`; the caller prefix in front of it is ignored.
const LEG_JOB_NAME = /gpu-tests-run \((\d+) GPU\)$/;
// Pytest's totals: comma-separated counts such as `2 failed, 40 passed, 1 warning` or `no tests ran`,
// then the session time, `12.34s` or `75.10s (0:01:15)`.
const COUNT = String.raw`\d+ [a-z]+(?: [a-z]+)*`;
const TOTALS = String.raw`(?:no tests ran|${COUNT}(?:, ${COUNT})*) in \d+(?:\.\d+)?s(?: \([^()]*\))?`;
// At default or higher verbosity pytest starts with this header and prints its totals between `=` rules.
const SESSION_HEADER = /^=+ test session starts =+$/;
const RULED_TOTALS = new RegExp(String.raw`^=+ (${TOTALS}) =+$`);
// With `-q` pytest prints no header, and its totals are a bare last line.
const BARE_TOTALS = new RegExp(String.raw`^(${TOTALS})$`);
// A passed test in the totals, as in the runner's own pass gate. An unexpected pass fails the run under `xfail_strict`.
const PASSED_COUNT = /(?:^|, )0*[1-9]\d* x?passed(?=,|$)/;
// The Modal runner writes this line after pytest's output when the run passed no test.
const NO_TEST_PASSED = /^NO TEST PASSED: /;
// CPython writes the first when the process dies and the second for an error it could only report while shutting down.
const FATAL_ERROR = /^Fatal Python error: /;
const SHUTDOWN_NOTICE = /^Exception ignored /;
const SUMMARY_CHARS = 300;

/** The artifact directory a leg's log is downloaded into. */
function logPath(outputDir, devices) {
  return path.join(outputDir, `gpu-pytest-output-${devices}gpu`, 'pytest-output.log');
}

function legTitle(devices) {
  return devices === 1 ? '1 GPU' : `${devices} GPUs`;
}

/** Map each leg's device count to its job conclusion, from the run's job list. */
function parseLegResults(jobs) {
  const results = {};
  for (const job of jobs) {
    const match = LEG_JOB_NAME.exec(job.name);
    if (match) results[Number(match[1])] = job.conclusion;
  }
  return results;
}

/** Read one leg's log without terminal colour codes, or null when the leg produced none. */
function readLog(file) {
  // eslint-disable-next-line no-control-regex
  return readTextIfPresent(file)?.replace(/\x1b\[[0-9;]*m/g, '') ?? null;
}

/**
 * The counts and time from pytest's final summary line, without its `=` rules, or '' when the log has none.
 *
 * pytest prints its totals ruled with `=` on both sides after a session header, and bare in a quiet run,
 * which prints no header. A log holding a session header is read for ruled totals only, and any other log
 * for bare totals only. The totals are the last line of that form; without a header that line must also end
 * the log, or come just before the runner's own note or an interpreter shutdown notice. A fatal interpreter
 * error anywhere after the totals discards them.
 *
 * This fallback is used when the workload supplies no usable totals file. A test can supply the totals
 * by printing a header and ruled totals, as a `pytester` test does, or by printing a matching line
 * before killing the process without a fatal interpreter error.
 */
function summaryLine(output) {
  const lines = output
    .split('\n')
    .map(line => line.trim())
    .filter(Boolean);
  if (NO_TEST_PASSED.test(lines.at(-1) ?? '')) lines.pop();
  const headed = lines.some(line => SESSION_HEADER.test(line));
  const form = headed ? RULED_TOTALS : BARE_TOTALS;
  const last = lines.findLastIndex(line => form.test(line));
  if (last < 0) return '';
  const after = lines.slice(last + 1);
  if (after.some(line => FATAL_ERROR.test(line))) return '';
  if (!headed && after.length && !SHUTDOWN_NOTICE.test(after[0])) return '';
  return form.exec(lines[last])[1];
}

/** What a leg's log fails to prove, as a heading label, or null when its totals record a passed test. */
function missingEvidence(summary) {
  if (!summary) return 'pytest summary missing';
  return PASSED_COUNT.test(summary.split(' in ', 1)[0]) ? null : 'no test passed';
}

/**
 * One leg's heading and summary, and its log text when the leg produced one.
 *
 * `lacksEvidence` marks a leg whose log is missing or blank, or whose totals are missing or record no
 * passed test; such a leg never reads as passed, even when its job did.
 */
function buildSection({ devices, result, outputDir }) {
  const file = logPath(outputDir, devices);
  const log = readLog(file);
  if (!log?.trim()) {
    return {
      body: `### ${missingHeading(result, legTitle(devices), 'pytest log missing')}\n\nPytest log unavailable. See the workflow run for details.\n\n`,
      text: null,
      lacksEvidence: true,
    };
  }
  // The workflow revision can report on an older workload that only uploaded the log.
  const totals = readTextIfPresent(path.join(path.dirname(file), 'pytest-totals.txt'));
  const summary = totals?.split('\n', 1)[0].trim() || summaryLine(log);
  const missing = missingEvidence(summary);
  const top = missing ? missingHeading(result, legTitle(devices), missing) : heading(result, legTitle(devices));
  const line = summary
    ? `**Summary:** ${inlineCode(clip(summary, SUMMARY_CHARS))}`
    : '**Summary:** the log has no pytest summary line; pytest may not have finished, see the log.';
  return { body: `### ${top}\n\n${line}\n\n`, text: log, lacksEvidence: missing !== null };
}

/**
 * Build the comment text for the legs of one run.
 *
 * The logs share what is left of the budget after the headings and wrappers, so no mix of long
 * logs can push the comment over GitHub's limit. Individual headings use only per-leg conclusions.
 */
function buildReport({ legs, jobResult, legResults = {}, outputDir, runUrl, commitLine = '' }) {
  const commit = commitLine ? `${commitLine}\n\n` : '';
  const sections = legs.map(devices => buildSection({ devices, result: legResults[devices], outputDir }));
  // A run whose job passed but left a leg without evidence is not shown as green either.
  const unproven = jobResult === 'success' && sections.some(section => section.lacksEvidence);
  const head = `## ${unproven ? MISSING_RESULTS.icon : icon(jobResult)} GPU test results\n\n**Job result:** ${icon(jobResult)} \`${jobResult}\`\n\n${commit}`;
  const link = `[Workflow run](${runUrl})`;
  const body = assembleReport({
    head,
    sections,
    link,
    budget: COMMENT_BUDGET,
    summary: 'Full test output',
    truncatedNote: '... truncated, see the workflow artifact for the full log',
  });

  return byteSize(body) <= COMMENT_HARD_LIMIT
    ? body
    : `${head}The report is too long for a comment; see the workflow artifacts.\n\n${link}`;
}

async function readLegResults({ github, context, core }) {
  try {
    const { data } = await github.rest.actions.listJobsForWorkflowRun({
      owner: context.repo.owner,
      repo: context.repo.repo,
      run_id: context.runId,
      per_page: 100,
    });
    return parseLegResults(data.jobs);
  } catch (error) {
    core.warning(`Could not read the per-leg job results: ${error.message}`);
    return {};
  }
}

/** Entry point for `actions/github-script`: comment the result of every leg on the pull request. */
async function report({ github, context, core, env = process.env, outputDir = 'test-outputs' }) {
  const body = buildReport({
    legs: JSON.parse(env.LEGS),
    jobResult: env.GPU_JOB_RESULT,
    legResults: await readLegResults({ github, context, core }),
    commitLine: await testedCommitLine({ github, context, sha: env.TESTED_SHA }),
    outputDir,
    runUrl: `${context.payload.repository.html_url}/actions/runs/${context.runId}`,
  });

  // Let a rejected write fail the workflow step, so a report that was not delivered shows as a failure.
  await github.rest.issues.createComment({
    owner: context.repo.owner,
    repo: context.repo.repo,
    issue_number: context.payload.pull_request.number,
    body,
  });
}

module.exports = {
  buildReport,
  legTitle,
  parseLegResults,
  report,
  summaryLine,
  COMMENT_HARD_LIMIT,
};
