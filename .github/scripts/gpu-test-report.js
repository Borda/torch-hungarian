'use strict';

// Builds the pull request comment for the GPU test run: one section per device-count leg, each with
// its own result, pytest summary line and log. `_modal-gpu-tests.yml` calls `report`; it lives here
// rather than inline in the workflow so `gpu-test-report.test.js` can run it without GitHub.

const path = require('node:path');

const { assembleReport, clip, heading, icon, inlineCode, readTextIfPresent } = require('./gpu-benchmark-report.js');
const { testedCommitLine } = require('./tested-commit.js');

// GitHub rejects a comment over 65536 characters. The logs share what the headings leave of the
// budget, and the hard limit is only reached when the headings alone are too long.
const COMMENT_BUDGET = 60000;
const COMMENT_HARD_LIMIT = 65000;
// A leg's job is named `gpu-tests-run (<devices> GPU)`; the caller prefix in front of it is ignored.
const LEG_JOB_NAME = /gpu-tests-run \((\d+) GPU\)$/;
// Pytest's last line: comma-separated counts such as `2 failed, 40 passed, 1 warning` or `no tests ran`,
// then the session time, `12.34s` or `75.10s (0:01:15)`, between `=` rules unless pytest ran with `-q`.
// Other lines that mention passed or failed tests, such as assertion messages, are not totals.
const COUNT = String.raw`\d+ [a-z]+(?: [a-z]+)*`;
const PYTEST_SUMMARY = new RegExp(String.raw`^(?:=+ )?((?:no tests ran|${COUNT}(?:, ${COUNT})*) in \d+(?:\.\d+)?s(?: \([^()]*\))?)(?: =+)?$`);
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

/** The counts and time from pytest's final summary line, without its `=` rules, or '' when the log has none. */
function summaryLine(output) {
  let summary = '';
  for (const line of output.split('\n')) {
    const match = PYTEST_SUMMARY.exec(line.trim());
    if (match) summary = match[1];
  }
  return clip(summary, SUMMARY_CHARS);
}

/** One leg's heading and summary, and its log text when the leg produced one. */
function buildSection({ devices, result, outputDir }) {
  let body = `### ${heading(result, legTitle(devices))}\n\n`;
  const log = readLog(logPath(outputDir, devices));
  if (log === null) {
    return {
      body: `${body}Pytest log unavailable. See the workflow run for details.\n\n`,
      text: null,
    };
  }
  const summary = summaryLine(log);
  body += summary
    ? `**Summary:** ${inlineCode(summary)}\n\n`
    : '**Summary:** the log has no pytest summary line; pytest may not have finished, see the log.\n\n';
  return { body, text: log };
}

/**
 * Build the comment text for the legs of one run.
 *
 * The logs share what is left of the budget after the headings and wrappers, so no mix of long
 * logs can push the comment over GitHub's limit. Individual headings use only per-leg conclusions.
 */
function buildReport({ legs, jobResult, legResults = {}, outputDir, runUrl, commitLine = '' }) {
  const commit = commitLine ? `${commitLine}\n\n` : '';
  const head = `## ${icon(jobResult)} GPU test results\n\n**Job result:** ${icon(jobResult)} \`${jobResult}\`\n\n${commit}`;
  const link = `[Workflow run](${runUrl})`;
  const body = assembleReport({
    head,
    sections: legs.map(devices => buildSection({ devices, result: legResults[devices], outputDir })),
    link,
    budget: COMMENT_BUDGET,
    summary: 'Full test output',
    truncatedNote: '... truncated, see the workflow artifact for the full log',
  });

  return body.length <= COMMENT_HARD_LIMIT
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

  // Let a rejected write fail the workflow step so label removal waits for delivery.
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
