# OpenVINO Agent Instructions

## Scope

These instructions apply to changes in this repository. Follow more specific
instructions and skills when they are available for the files being changed.
Skills are available through `.agents/skills/`, a symlink to `.claude/skills/`;
if the checkout has it as a plain file (Git `core.symlinks=false`), use
`.claude/skills/` directly. Load a skill when its description matches the task;
a matching skill comes first.
For code reviews, start with `.agents/skills/code-review/SKILL.md` and then
load the component references selected by its path-routing table. Always load
and follow `.agents/skills/code-review/references/delivery.md` exactly: the review report
must be the final message, must end with the review summary table, and nothing
may be emitted after it. Ownership and automatic maintainer review requests are
defined separately in `.github/CODEOWNERS`.

## Repository practices

- When planning or implementing a change intended for a pull request, follow
  [CONTRIBUTING_PR.md](../CONTRIBUTING_PR.md): before writing code, run the
  duplicate-work checks in "Before You Start" and stop to report any overlapping
  work; before requesting review, complete "Ensure Change Quality", including
  the past-review check.
- Inspect the relevant implementation, tests, build files, and documentation
  before editing.
- Before editing anything beyond a trivial change, identify the existing
  abstraction or extension point the change fits, such as a transformation
  pass, a frontend operation translator, a plugin-specific pass, or a property,
  and keep the change in the owning component. If `src/core/`, `src/inference/`,
  shared code in `src/common/`, or a public API must change, first look for a
  design where it does not, and explain in the PR description why the change is
  necessary.
- Optimize for the simplest codebase after the change, not the smallest diff:
  a small refactor that removes a special case beats a shorter patch that adds
  one.
- Keep changes focused on the requested behavior. Preserve unrelated local
  work and do not rewrite or revert changes outside the task.
- Follow existing APIs, naming, ownership, error-handling, localization, and
  test patterns. Prefer existing helpers over duplicated logic.
- Preserve type safety and public API compatibility. Treat model data, files,
  and other external input as untrusted.
- Report errors explicitly using the repository's established mechanisms.
  Do not hide failures behind broad catches, silent defaults, or fallback
  behavior that changes semantics.
- Update directly related documentation and tests for user-visible or
  behavioral changes.

## Validation

- Run the smallest relevant formatter, linter, build, or test command after
  editing. Expand validation when targeted checks reveal broader impact.
- Do not claim validation passed when a required dependency, build, or test was
  unavailable; state the limitation and the exact command or failure.
- Review the final diff for accidental files, generated-file changes, secrets,
  debug output, and temporary artifacts.

## Safety

- Never expose credentials or secrets. Share private data or repository
  content with external services only within the user's authorized scope;
  this permits authorized GitHub pull requests and review comments.
- Do not commit secrets or create destructive changes without explicit
  authorization.

## Useful documentation

- Contributor and developer documentation: [docs/dev/index.md](../docs/dev/index.md)
- Build guide: [docs/dev/build.md](../docs/dev/build.md)
- Coding style: [docs/dev/coding_style.md](../docs/dev/coding_style.md)
- Testing and coverage: [docs/dev/test_coverage.md](../docs/dev/test_coverage.md)

Use the component's nearest `README.md`, developer documentation, tests, and
build instructions in addition to a matching skill, or instead of it when no
skill matches; they take precedence over general assumptions. For frontend
work, use the frontend index [src/frontends/README.md](../src/frontends/README.md)
to find the relevant documentation and source directory.
