---
name: ov-agentic-workflows
description: Author, edit, compile, validate, and debug any OpenVINO gh-aw agentic workflow (e.g. ci-doctor, ci-doctor-mq, and any future ones) and their shared safe-output jobs under .github/workflows/shared/agentic-workflows. Use when a user wants to create a new agentic workflow; change an existing one's prompt, triggers, tools, permissions, or safe-outputs; add or edit a shared job/step; recompile a .lock.yml; update a workflow's persisted-state JSON schemas; or test a workflow via workflow_dispatch. Do NOT use for regular (non-agentic) GitHub Actions workflows, plugin/runtime code, or diagnosing a specific live CI failure.
---

# Work on OpenVINO Agentic Workflows

Guides changes to **any** `gh-aw` agentic workflow in this repository and its shared jobs — not just
the ones that exist today. New agentic workflows are expected to be added over time; treat every
`.github/workflows/*.md` file with `gh-aw` frontmatter (`on:`, `engine:`, `safe-outputs:`, etc.) as in
scope for this skill.

**Read [docs/dev/ci/github_actions/agentic_workflows.md](../../../docs/dev/ci/github_actions/agentic_workflows.md) first** — it documents the workflows that exist today (`ci-doctor`, `ci-doctor-mq`, `ci-doctor-post-commit`) in
detail: what they are, how they are built, their algorithms, and the shared jobs. Treat it as the
worked example of the concepts in this skill, and keep it up to date (see the **Skill
self-improvement** section below) whenever a new agentic workflow is added or an existing one changes
meaningfully.

For the framework itself, consult the official [GitHub Agentic Workflows (`gh-aw`) documentation](https://github.github.com/gh-aw/introduction/overview/) — the authoritative reference for frontmatter
keys, `imports`, `safe-outputs`, tools, and the `gh aw compile` workflow.

## Identifying agentic workflows

* **Source files**: `.github/workflows/*.md` with a `gh-aw` YAML frontmatter (`on:`, `engine:`,
  `safe-outputs:`, `tools:`, ...) — as opposed to a plain `.yml` workflow.
* **Compiled output**: each source `<name>.md` compiles to a generated `<name>.lock.yml` in the same
  directory. This is what GitHub Actions actually runs.
* **Shared building blocks**: fragments imported by one or more agentic workflows live under
  `.github/workflows/shared/agentic-workflows/*.md`. There are two kinds:
  * **Job/step fragments** define only the job *interface and wiring* (inputs, `permissions:`, steps);
    the actual logic lives in standalone Python scripts under `.github/scripts/agentic-workflows/*.py`
    (one per job, plus a shared `common.py`). A shared job step sparse-checks-out that scripts
    directory and runs its script.
  * **Prompt fragments** (`ci-doctor-*.md`) carry shared *prompt text* parameterised with an
    `import-schema`; importers pass their flavour via `uses:`/`with:` and
    `${{ github.aw.import-inputs.<key> }}` is substituted at compile time in both frontmatter and body.
    They may also carry flavour-dependent frontmatter (`tools.repo-memory`, `post-steps`).
* **Known examples today**: `ci-doctor.md` (on-demand PR investigator), `ci-doctor-mq.md` (automatic
  merge-queue investigator), `ci-doctor-post-commit.md` (automatic post-commit investigator,
  report-only — never re-runs/re-queues), and `ci-doctor-remediation.md` (weekly/`workflow_dispatch`
  maintenance job that consumes the two doctors' knowledge base read-only and opens up to 3 draft
  remediation PRs plus a Markdown report artifact). The two automatic investigators share their whole
  protocol via the `ci-doctor-investigation-protocol.md` / `ci-doctor-knowledge-base.md` /
  `ci-doctor-reporting.md` prompt fragments; their own bodies hold only workflow-specific addenda.
  `ci-doctor-remediation.md` reuses the `collect-ci-doctor-history.md` step fragment
  (`collect_ci_doctor_history.py`) to pre-download the recent knowledge base. Do not assume this is the
  complete list — check `.github/workflows/*.md` for the current set of `gh-aw` sources, since more
  will be added over time.

## Golden rules

1. **Never edit a `.lock.yml` by hand.** It is generated. Edit the `.md` source (or an imported shared
   file), then recompile. If a user skips recompilation, tell them to recompile themselves before committing.
2. **Never read `.lock.yml` file directly.** It is a generated artifact; the source `.md` is the authoritative description of the workflow.
3. **Always recompile after editing** any `.md` source or imported file:
   ```bash
   gh aw compile
   ```
   Commit the `.md` **and** the regenerated `.lock.yml` together in the same change.
4. **Keep trigger guards intact.** Agentic workflows commonly gate execution with an `if:` condition
   (an actor allow-list, a specific event/conclusion combination, a slash command, etc.). Do not loosen
   a guard without explicit intent — re-read the workflow's own description of how it is
   invoked/triggered first.
5. **Preserve source-inspection safeguards.** Investigative workflows typically cap how much of the
   codebase the agent may read (file/search budgets, PR-diff-first, "stop and report" conditions). Keep
   these bounds when editing a prompt — they bound cost and blast radius.
6. **Respect `safe-outputs` as the only side-effect boundary.** The agent itself must never be granted
   permission to directly comment, notify, merge, or otherwise mutate shared state — that must go
   through a `safe-outputs` job with its own narrowly-scoped `permissions:`.

## Common tasks

### Create a new agentic workflow
1. Author `.github/workflows/<name>.md` with `gh-aw` frontmatter (`on:`, `permissions:`, `engine:`,
   `network:`, `tools:`, `safe-outputs:`, `imports:` as needed) and a natural-language body describing
   the mission and investigation/action protocol.
2. Reuse existing shared jobs/steps under `.github/workflows/shared/agentic-workflows/` instead of
   duplicating logic (for example log pre-download, notification jobs) — add a new shared file only for
   genuinely new, reusable behavior.
3. Give the workflow the narrowest `permissions:` and the smallest `safe-outputs` surface it needs.
4. Recompile (`gh aw compile`) and commit the `.md` and the generated `.lock.yml` together.
5. Extend [docs/dev/ci/github_actions/agentic_workflows.md](../../../docs/dev/ci/github_actions/agentic_workflows.md) with the new workflow, and apply
   the **Skill self-improvement** guidance below.

### Edit a workflow's prompt, triggers, tools, or permissions
1. Edit the frontmatter or body of the relevant `.md` source. If the text you want to change lives in
   a shared `ci-doctor-*.md` prompt fragment, edit it **there** (once) — never re-add a diverging copy
   to a workflow body. Flavour-dependent wording goes behind an `import-schema` input; behaviour that
   applies to a single workflow goes in that workflow's own body (the "Workflow-Specific Instructions"
   section, which the shared fragments tell the agent to read and prefer on conflict).
2. If you touch `on:`/`if:`, re-read that workflow's own "how it is invoked/triggered" description
   (in the doc, or in the workflow's frontmatter comment) to keep the guard semantics correct.
3. Recompile and commit both files. Editing a prompt fragment requires recompiling **every** workflow
   that imports it (fragment text is inlined at compile time, unlike a workflow's own body).

### Add or change a shared safe-output job or step
1. Decide what you are changing:
   * **Job logic** (what the step actually does) lives in `.github/scripts/agentic-workflows/<name>.py`
     (shared helpers in `common.py`) — edit the Python there.
   * **Job interface / wiring** (inputs, `permissions:`, which script runs, step order) lives in the
     shared `.md` under `.github/workflows/shared/agentic-workflows/` — edit that, then recompile.
2. A *step* fragment has no `on:` and is prepended to importers; a *safe-output job* lives under
   `safe-outputs.jobs:`.
3. Ensure every consuming workflow lists the file under `imports:` and that its body instructs the
   agent when to call the new safe output.
4. Give each safe-output job the **narrowest** `permissions:` it needs.
5. Recompile every workflow that imports the file (only needed when the `.md` changed).

### Add a new safe output
- Define the job (inputs, `permissions`, steps) in a shared file (or inline if genuinely single-use),
  import it, and document in the workflow body exactly when the agent may emit it and any valid
  combinations with other safe outputs. Remember: **all numeric-looking safe-output fields must be
  passed as strings** (see pitfalls).

### Change a workflow's persisted-state / schema format
Some agentic workflows persist structured JSON state across runs (for example via the `repo-memory`
tool). If a workflow you're changing does this:
1. Update the matching JSON Schema file (typically under a workflow-specific directory such as
   `.github/ci-doctor-mq/schemas/`).
2. Update the write/validation instructions in the workflow's `.md` body so the agent writes
   conforming artifacts.
3. Validate a sample artifact against the schema, e.g.:
   ```bash
   python3 -c "import jsonschema, json, sys; jsonschema.validate(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))" sample.json path/to/schema.json
   ```

## Pitfalls to check before finishing

General, applies to any agentic workflow:
- **Lock file out of date** — did you run `gh aw compile` and stage the `.lock.yml`?
- **Safe-output typing** — every numeric-looking field (e.g. `pr_number`, counts) must be a quoted
  string, never a bare number, unless the field is explicitly typed otherwise.
- **Permission creep** — did you give the agent job or a safe-output job broader `permissions:` than it
  needs?
- **Guard regressions** — does the workflow still only run for the intended trigger/actor/event after
  your change?

Known pitfalls from existing workflows (check whether they still apply, and add new ones as you find
them — see below):
- **Model routing** — use top-level `model: router` plus one top-level `model-routing:` block
  (`allowed-models`, `learning`); `engine.model-routing` is deprecated. `learning: observe` adds a
  `push_routing_history` job with `contents: write` on `memory/adaptive-routing/<workflow>`.
  Its `allowed-models` shortlist limits only the main agent; `models.allowed` instead restricts
  all inference requests, including sub-agents and built-in agents. All four workflows share one
  shortlist (see the developer doc); keep them identical. The router classifies from the *rendered prompt* only;
  files (pre-downloaded logs) and agent-job `steps.*` outputs never reach it. Feed routing signal
  through a pre-activation job output (`needs.check_overall_status.outputs.failure_summary`),
  bounded and sanitised (no backticks, `${{`, `{{`, multi-line values), and labelled as untrusted data.
  The `needed_effort` output is rendered outside that block, so build it only from counts and fixed
  strings (never log text), and keep it a hint that does not relax investigation budgets.
- **Automatic investigation gate** — MQ and Post-Commit import `check-overall-status.md` and declare
  `on.needs: [check_overall_status]`; preserve the `should_investigate` output guard. The API identifies
  `Overall_Status` by its `ci/gha_overall_status*` display name, not the YAML job ID. Only `failure`
  qualifies, including manual dispatches. Shared imports cannot define `on.steps`/`on.permissions`;
  use an imported custom job with `on.needs` declared in each root workflow. Carry its resolved
  repository/run/attempt outputs to the downloader and prompt; use the attempt-specific jobs endpoint,
  since a rerun can otherwise make the downloader inspect a different attempt than the gate.
- **PR comment collapsibles** (`ci-doctor`) — keep the overview visible and use a separate
  collapsed-by-default `<details>` block per pipeline. HTML-escape dynamic `<summary>` text and leave
  blank lines around the Markdown body. This GitHub-only formatting must not leak into Teams reports.
- **Teams markdown** (`ci-doctor-mq`) — Adaptive Cards render a limited subset; use `~~~` (tilde)
  fences for log excerpts, no raw HTML (`<details>`, `<br>`, `<table>`).
- **Signature hashing** (`ci-doctor-mq`) — the pattern hash must stay job-agnostic (normalized error +
  category, no job name), or recurrence counting breaks.
- **Read-only knowledge base** (`ci-doctor`) — must never write under `/tmp/gh-aw/repo-memory/default/`;
  only `ci-doctor-mq` (branch `memory/ci-doctor-mq`) and `ci-doctor-post-commit` (branch
  `memory/ci-doctor-post-commit`) write to their own memory branches.
- **Rerun strings are human-approved only** (`ci-doctor-mq`, `workflow_rerunner.yml`) — the rerunner
  restarts every failed pipeline whose log matches a string, so it reads only
  `.github/scripts/workflow_rerun/errors_to_look_for.json` (never the memory branch). The agent must never
  edit that file: the `rerun_search_string` in `mq/patterns/` is a candidate, submitted via
  `propose_rerun_pattern` (`propose-rerun-pattern.md`), which opens a review PR against `master` appending
  it with ticket `9999999`. The job authenticates with the `RERUNNER_DB_UPDATE` secret (not
  `GITHUB_TOKEN`, whose PRs would not trigger CI).
  Candidate and sample evidence must be single-line: normalization otherwise joins CR/LF boundaries
  into matches the line-by-line rerunner cannot reproduce. Bare test names also match passing logs.
  Require both job and step conclusions to be `failure`, and map the evidence line to that step:
  downloaded logs include successful steps, and the downloaded job list includes cancelled and timed-out jobs.
- **Compiler version drift** — before compiling, compare `gh aw version` with the setup-cli `version`
  in [agentic_workflows_check.yml](../../../.github/workflows/agentic_workflows_check.yml).
  If they differ, resolve the latest stable release with
  `gh release view --repo github/gh-aw --json tagName --jq .tagName`, update the workflow's version,
  and install that same release locally (`gh extension remove gh-aw && gh extension install
  github/gh-aw --pin <version>`; `gh extension upgrade` has no `--pin`). Verify both versions match
  before running `gh aw compile`. A compiler upgrade can regenerate every lock file; include all
  affected generated files, since the CI check recompiles every workflow and rejects any diff.
  Do not keep an older compiler just to match existing lock-file metadata. Review action-pin changes:
  recompilation may revert Dependabot updates, and any pin correction must also be reproducible by
  the CI compilation check.
- **`workflow_run` branch scope** (`CTR-021`, gh-aw ≥ v0.93) — `on.workflow_run.branches` must be a
  non-empty positive list. For merge-queue triggers use `gh-readonly-queue/**`: merge-queue runs always
  execute on those base-repo branches, even for PRs from forks.
- **Teams source badge** (`notify-teams.md`) — the shared Teams job is used by both `ci-doctor-mq` and
  `ci-doctor-post-commit`; each must pass the `source` input (`merge_queue` / `post_commit`) so the
  card shows the right `[MQ]` / `[PC]` badge and uploads the correctly-named statistics artifact.
- **Statistics payload limits** — custom safe-output strings are capped at 10 KiB. Never send the
  full pattern database through `notify_teams` arguments or trim it to fit; the notification job
  builds complete statistics from the current run's investigations artifact after the agent exits.
- **Schema-validator interpreter** — the pre-agent step installs `jsonschema` into setup-python's
  environment. Invoke `"$pythonLocation/bin/python3"` with format checking; plain `python3` may
  select the system interpreter. Include the `format-nongpl` extra: without its optional dependencies,
  even `FormatChecker()` can silently accept invalid timestamps. RFC 3339 permits lowercase `t`/`z`;
  normalize them before passing schema-validated timestamps to `datetime.fromisoformat`.
  Never use partial ad-hoc checks.
- **Safe-output runner dependencies** — safe-output jobs run on separate runners from pre-agent
  steps. Check out the schemas and install their validation dependencies in the safe-output job
  itself; do not assume packages or files installed by an earlier job are available. For
  `download-artifact`, a single artifact matched by `pattern` is extracted directly into `path`;
  handle this root layout as well as artifact-name subdirectories when multiple matches are possible.
- **Attempt-specific step provenance** — use `failed-jobs.json` job/step conclusions and timestamps
  for rerun-pattern verification; querying the latest jobs can silently inspect a newer attempt.
  Manual dispatches have no `workflow_run` payload: use the gate-resolved target, including for
  link-only remediation, and keep the MQ `should_investigate` guard outside the dispatch alternative.
- **Secrets** — new Teams/queue-style behavior may need dedicated secrets (e.g. `TEAMS_WEBHOOK_URL`,
  `MERGE_QUEUE_TOKEN`); the default `GITHUB_TOKEN` cannot re-trigger `merge_group` runs.
- **MQ re-add safety** — pass the pre-analysis PR `head_sha`, never a refreshed head. Re-add
  requires the latest queue event's `reason: failed_checks` and `beforeCommit` matching the
  run's synthetic merge-group SHA, not the PR head. Manual removals and missing evidence
  must not enqueue. See the remediation job documentation.
- **Import ordering** (`ci-doctor-*.md` fragments) — gh-aw inlines imported bodies *before* the
  workflow's own body, in `imports:` order; workflow-specific text can therefore only follow the shared
  protocol, never interleave with it. Keep the `name:` frontmatter key so the fragment's H1 does not
  rename the workflow, and never leave a `${{ github.aw.import-inputs.* }}` key unsupplied — every
  `import-schema` input is `required`, so `gh aw compile` fails on a missing `with:` value.

## Skill self-improvement

This skill must evolve alongside the agentic workflows it describes. Whenever you make a change that
reveals a new rule, reusable pattern, shared job, or footgun, **update this file** (and its mirror,
see below) before finishing:

- **New agentic workflow added** — update the "Known examples today" note, and make sure
  [docs/dev/ci/github_actions/agentic_workflows.md](../../../docs/dev/ci/github_actions/agentic_workflows.md) documents it.
- **New shared job/step introduced** — mention it under "Common tasks" if it changes how a common task
  should be done (e.g. a new reusable notification or remediation pattern).
- **New footgun discovered** (a safe-output typing quirk, a rendering limitation, a required
  permission/secret, a validation step that was missed) — add it to "Pitfalls to check before
  finishing".
- **A rule becomes obsolete** (a workflow is removed, a schema path changes, a guard is redesigned) —
  update or remove the corresponding entry instead of leaving stale guidance in place.
- **Keep it concise** — prefer linking to the (now-updated) doc over duplicating detail here; this
  skill should stay a short, actionable checklist, not a second copy of the documentation.
- **Keep mirrors in sync** — this skill is duplicated under `.claude/skills/ov-agentic-workflows/SKILL.md`
  for tool compatibility. When you edit one copy, apply the identical edit to the other so they never
  drift apart.
