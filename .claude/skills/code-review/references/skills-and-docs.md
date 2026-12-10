# Skills, Agent Instructions, and Developer Documentation Review

Report a verified violation of any rule below as a finding.

- **One source of truth.** Conventions for writing code belong in developer
  docs (the component `README.md` and `docs/`, `docs/dev/coding_style.md`).
  Skills link to them and add only the agent procedure, as
  [transformations.md](transformations.md) does. Keep one copy of each rule
  and link to it, including from `.github/agents-prototype/` skills.
- **Claims match the code.** Every name, path, default, command, and described
  behavior is true at the reviewed revision. Verify it in the code, not in
  other docs.
- **No contradictions.** A changed rule does not contradict other docs,
  skills, [code-review](../SKILL.md), [delivery.md](delivery.md), or
  `.clang-tidy`. Overlapping instructions state which one wins.
- **Leave tooling checks to tooling.** Do not add rules or report findings that
  a compiler warning, clang-format, an enabled clang-tidy check,
  `.github/scripts/skills/validate.py` (`SKILL.md` frontmatter), or lychee
  (relative links) catches; propose enabling a disabled check instead. lychee
  skips `#anchors`, so check those by hand.
- **Routing changes.** A `code-review` routing row that matches many PRs
  changes every review: ask to compare reviews of a few PRs with and without
  it.
- **Ownership.** A component-owned doc or skill needs its own CODEOWNERS line
  after `/**/*.md`, which otherwise routes it to docs maintainers only.
- **Discoverability.** A new developer doc is linked from its component
  `README.md` or `docs/dev/index.md` and, if it states coding conventions, from
  the review reference of its component. A new skill reference is linked from
  the skill that loads it, and a new skill's `description` says when to use it
  and does not overlap an existing skill.
- **Structure.** Follow the
  [developer documentation guide](../../../../docs/dev/dev_doc_guide.md).
