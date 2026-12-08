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
  readJobResults,
  readTextIfPresent,
  MISSING_RESULTS,
} = require('./gpu-benchmark-report.js');

// GitHub rejects a comment over 65536 characters. The logs share what the headings leave of the
// budget, counted in UTF-8 bytes as in `gpu-benchmark-report.js`, and the hard limit is only reached
// when the headings alone are too long.
const COMMENT_BUDGET = 60000;
const COMMENT_HARD_LIMIT = 65000;
// A leg's job is named `gpu-tests-run (<devices> GPU)`; the caller prefix in front of it is ignored.
const LEG_JOB_NAME = /gpu-tests-run \((\d+) GPU\)$/;
const SUMMARY_CHARS = 300;

/** The artifact directory a leg's log is downloaded into. */
function logPath(outputDir, devices) {
  return path.join(outputDir, `gpu-pytest-output-${devices}gpu`, 'pytest-output.log');
}

function legTitle(devices) {
  return devices === 1 ? '1 GPU' : `${devices} GPUs`;
}

/** Read one leg's log without terminal colour codes, or null when the leg produced none. */
function readLog(file) {
  // eslint-disable-next-line no-control-regex
  return readTextIfPresent(file)?.replace(/\x1b\[[0-9;]*m/g, '') ?? null;
}

/** Render the leg with its log and pytest totals when available. */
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
  const totals = readTextIfPresent(path.join(path.dirname(file), 'pytest-totals.txt'));
  const summary = totals?.split('\n', 1)[0].trim();
  // The runner already fails a leg when no test passed.
  const missing = summary ? null : 'pytest summary missing';
  const top = missing ? missingHeading(result, legTitle(devices), missing) : heading(result, legTitle(devices));
  const line = summary
    ? `**Summary:** ${inlineCode(clip(summary, SUMMARY_CHARS))}`
    : '**Summary:** pytest totals are unavailable. See the log for details.';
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

/** Entry point for `actions/github-script`: comment the result of every leg on the pull request. */
async function report({ github, context, core, env = process.env, outputDir = 'test-outputs' }) {
  const { TESTED_SHA: sha } = env;
  const repoUrl = context.payload.repository.html_url;
  const body = buildReport({
    legs: JSON.parse(env.LEGS),
    jobResult: env.GPU_JOB_RESULT,
    legResults: await readJobResults({ github, context, core }, LEG_JOB_NAME),
    commitLine: sha ? `**Tested commit:** [\`${sha.slice(0, 7)}\`](${repoUrl}/commit/${sha})` : '**Tested commit:** unknown',
    outputDir,
    runUrl: `${repoUrl}/actions/runs/${context.runId}`,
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
  report,
};
