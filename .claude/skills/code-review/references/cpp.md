# C++ Review

Applies to every changed `*.cpp`, `*.hpp`, `*.h`, and `*.inl` file that is C++, together with the owning component
reference. Headers that must also compile as C (such as the C API) keep C-compatible declarations: do not request
C++-only constructs there. Do not ask for alternatives that support older standards or flag C++20 features, unless the
target's CMake explicitly pins an older standard. Formatting, naming, and clang-format are enforced by tooling, see
`ov-ensure-coding-style`; do not report them here.

A component's own guide or `.clang-tidy` overrides these rules: do not request what that configuration disables, and
do not report what it enables, since CI reports it.

The rules describe patterns, not specific classes or functions. When a rule refers to "the project's" macro, helper, or
type, find it by reading the surrounding code and the component guide; do not assume a name.

Generic checks (bounds, lifetime, races, performance, tests, caller contracts) are in the `code-review` priority
checklist; the C++ rules add only the C++-specific details.

## How to review the code

Read each changed function in full, then walk it with these questions. The evidence rules of `code-review` apply
to every finding.

1. **Signature and declarations.** For every parameter: is it read, modified, stored, or consumed? Does the type say so
   (`const T&`, `T&`, `T` + move, `T&&`, smart pointer)? For every local: is `auto` deducing a copy where a reference
   was meant?
2. **Data flow of each object.** Trace where it is created, copied, moved, and last used. Look for use after a move,
   copies at the last use, and references to temporaries or to elements of a container that may grow.
3. **Every exit path.** Early returns, thrown exceptions, and `continue` or `break` inside loops: does each path release
   resources, keep invariants, and leave members initialized?

## Rules

The rules are in [C++ conventions](../../../../docs/dev/coding_style.md#c-conventions); load that section.

- **Mandatory requirements:** Errors (checked return values and `catch (...)`), Ownership and lifetime, Object
  invariants, Null, bounds, and numeric safety, and Concurrency. Every violation is fixed before merge. Treat them as
  part of the review, not as follow-up work.
- **Recommendations:** all other sections. Report one only when its consequence is material, as a low finding; it does
  not block a merge.
