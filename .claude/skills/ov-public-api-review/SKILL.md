---
name: ov-public-api-review
description: Review OpenVINO public API changes (installed or developer-package headers, exported symbols, interfaces implemented by plugins or extensions, public properties, serialized or cache formats, language-binding APIs, and the installed CMake package contract) to detect breaking or risky design changes and decide whether the change can affect the production library and needs manual review. Use when a pull request, branch, commit, or local diff touches such surfaces. Do not use for internal-only changes, code style, or general C++ correctness; use code-review for those.
---

# OpenVINO Public API Review

## Purpose

Answer two questions from the diff and the repository:

1. Can this change break or alter existing production use?
2. Does it need a manual review by an API owner?

Review the contract and the design only. Language-level C++ practices and style are out of scope. Do not propose
redesigns; state the problem, the affected consumer, and the evidence. Do not name specific classes or functions
unless the diff touches them.

## Inputs

The same steps work in CI and in a local session. Ask for the target if it is missing:

- **Pull request:** number or URL. Use `gh pr diff <n>` if `gh` exists, otherwise fetch `pull/<n>/head` and diff the
  merge base against it.
- **Branch:** diff the merge base of the target branch and `HEAD` against `HEAD`.
- **Commit range `A..B`:** compare `A` against `B`; do not substitute the current `HEAD` for either endpoint.
- **Working tree:** say whether staged, unstaged, or both are reviewed.

Record the base and head SHAs. Read the PR description. Treat author explanations as leads, not proof.

## Review depth

- **On GitHub (default):** read the changed files in full and the direct references to the changed declarations,
  including the unchanged callers and tests needed to verify a mitigation. Apply the steps below once, and mark
  anything not verified as `Unknown`.
- **Locally:** you may also search the whole repository for callers, overriders, and implementers, compare with the
  bindings and the documentation, and inspect install and export rules.

## Steps

1. **Find the public surface in the diff.** Classify each changed file:
   - *Public:* installed headers (check the install rules: an `include/` directory is not necessarily installed),
     exported symbols, public properties, the C API, and the Python and JavaScript bindings.
   - *Developer API:* `dev_api` directories, used by plugins and out-of-tree extensions, and the installed CMake
     package contract (exported targets, package configuration files, developer-package functions and macros).
   - *Contract outside headers:* serialized model, cache, or blob formats; property and attribute names; documentation
     of operations and properties.
   - *Implementer interface:* an interface that plugins, extensions, frontends, or callbacks implement.
   - *Generated:* generated files (for example Python `.pyi` stubs) are skipped; review the bindings or generator they
     come from.
   - *Internal:* everything else.

   If every change is internal and none affects a public, developer, implementer, or data or format contract, say so
   and stop with verdict "None".
2. **Classify each change** with [breaking-changes.md](references/breaking-changes.md).
3. **Check consumers and mitigation.** Who calls, overrides, or implements it? Is there a deprecation with a removal
   release, a preserved old path, a test of the old path, or a documented opt-in? Verify the mitigation at the reviewed
   head, including unchanged code and tests; a description alone is not evidence.
4. **Challenge each candidate.** Name the consumer, the mechanism, and the counterevidence (not exported, no consumer,
   old path kept). Report a break only when the mechanism is shown; otherwise report a risk.
5. **Give the verdict.**

## Verdict

| Impact | Meaning | Manual review |
| --- | --- | --- |
| High | Source, data, implementer, C API, or behavior break with no working mitigation | Required |
| Medium | Break softened only by a deprecation window, a possible behavior change, a changed implementer interface, or evidence missing | Required |
| Low | New public surface only, or only C++ binary-compatibility hints | Recommended: owner confirms need and naming |
| None | Internal or developer-only changes with no contract effect, tests, or documentation with no public-contract effect | Not required |

Take the highest rating of all items. C++ binary-compatibility findings are hints and never raise the impact above Low
by themselves (see the catalog). Passing CI does not lower the rating: tests exercise only in-repository consumers.

C++ `dev_api` headers may change without a deprecation window or a compatibility path: do not request them. When the
in-repository consumers are updated, rate a source break there Low and name the affected consumers. Preserve Medium for
an implementer break, and keep the full rating for a silent behavior change, the installed CMake package contract, and
data or format contracts.

## Output

Inside `code-review`, follow its [delivery contract](../code-review/references/delivery.md). Its summary table has no
impact level, so add one row `Public API compatibility`, write `Impact <level>, manual review <decision>` in the
evidence column, and use these assessments:

| Result | Summary table assessment |
| --- | --- |
| `Breaks` with no mitigation | Confirmed defect |
| `Breaks` softened only by a deprecation window, `Risk`, or `Unknown` | Needs verification |
| Owner decision needed (surface growth, intended break) | Design question |
| `Hint`, `None` | No issue found |

Otherwise write one final message with:

1. **Verdict:** `Public API impact: <High|Medium|Low|None>. Manual review: <Required|Recommended|Not required>.`, the
   reviewed baseline, and whether inspection was complete or partial.
2. **Compatibility matrix:** one row per dimension, each `Breaks`, `Risk`, `Hint`, `None`, or `Unknown`, with evidence.

   | Dimension | Question |
   | --- | --- |
   | Source | Does existing client code still compile with the same meaning? |
   | Binary | Does an existing client still link and run (C API strict, C++ hints only)? |
   | Behavior | Does the same call and input give the same result and side effects? |
   | Data | Can new code read old artifacts, and old code read new ones where required? |
   | Implementers | Does an existing plugin or extension still load and work? |
3. **Findings**, by descending impact: location, what changed, who is affected and how, and existing mitigation.
4. **Questions for the owner** that the diff cannot answer, such as whether a break targets a major release.
