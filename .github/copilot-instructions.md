# OpenVINO Agent Instructions

## Scope

These instructions apply to changes in this repository. Follow more specific
instructions and skills when they are available for the files being changed.
Skills are available through `.agents/skills/`, a symlink to `.claude/skills/`;
if the checkout has it as a plain file (Git `core.symlinks=false`), use
`.claude/skills/` directly. Load a skill when its description matches the task,
and read it before other documentation.
For code reviews, start with `.agents/skills/code-review/SKILL.md` and then
load the component references selected by its path-routing table. Always load
and follow `.agents/skills/code-review/references/delivery.md` exactly: the review report
must be the final message, must end with the review summary table, and nothing
may be emitted after it. Ownership and automatic maintainer review requests are
defined separately in `.github/CODEOWNERS`.

## Design principles

- The code must stay maintainable after every change. Before choosing an
  approach, ask what the codebase would look like if the same kind of change
  were repeated hundreds of times, and prefer the one that keeps the design
  clean and complexity low.
- Integrate new functionality into the existing structure instead of attaching
  it to the side. Extend or generalize an existing similar mechanism, such as a
  pass, translator, or helper, rather than adding a model- or case-specific
  copy, and place shared logic where all its users can reach it. Introduce a new
  abstraction only when it clearly pays off. If this requires a refactor beyond
  the task, propose it to the user first.
- Keep every feature, fix, and optimization as small and simple as it can be,
  in design and in code. Judge size by the resulting codebase, not by the diff:
  a short refactor that removes a special case is better than a shorter patch
  that adds one.

## Repository practices

- When planning or implementing a change intended for a pull request, read and
  follow [CONTRIBUTING_PR.md](../CONTRIBUTING_PR.md). Run its duplicate-work
  checks before the first edit, not after the fix is written.
- Inspect the relevant implementation, tests, build files, and documentation
  before editing.
- Keep changes focused on the requested behavior. Preserve unrelated local
  work and do not rewrite or revert changes outside the task.
- Follow existing APIs, extension points, naming, ownership, error-handling,
  localization, and test patterns. Prefer existing helpers over duplicated
  logic.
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

Start from [docs/dev/index.md](../docs/dev/index.md) for developer
documentation. Use the component's nearest `README.md`, developer
documentation, tests, and build instructions in addition to a matching skill,
or instead of it when no skill matches; they take precedence over general
assumptions. For frontend work, use the frontend index
[src/frontends/README.md](../src/frontends/README.md) to find the relevant
documentation and source directory.
