# C++ Review

Applies to every changed `*.cpp`, `*.hpp`, `*.h`, and `*.inl` file that is C++, together with the owning component
reference. Headers that must also compile as C (such as the C API) keep C-compatible declarations: do not request
C++-only constructs there. C++20 is the project baseline: do not ask for alternatives that support older standards, and
do not flag C++20 features, unless the target's CMake explicitly pins an older standard. Formatting, naming, and
clang-format are enforced by tooling, see `ov-ensure-coding-style`; do not report them here.

The rules describe patterns, not specific classes or functions. When a rule refers to "the project's" macro, helper, or
type, find it by reading the surrounding code and the component guide; do not assume a name.

Most of the core runtime has no clang-tidy configuration, and a nightly Coverity scan (`.github/workflows/coverity.yml`)
reports what review misses. Treat the analyzer defect classes below as part of the review, not as follow-up work.

The rules have two levels:

- **Mandatory requirements:** correctness, safety, and error-handling rules. Every violation is fixed before merge.
- **Recommendations:** performance, style, and maintainability preferences. Report one only when its consequence is
  material, as a low finding; it does not block a merge.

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
4. **Every value that crosses a boundary.** Sizes, indices, offsets, shapes, and pointers from callers, models, or
   files: are they validated before use (null, empty, zero, dynamic, overflow, signed/unsigned)?
5. **Every loop.** Per-iteration allocation, copy, lookup, or lock that could move out of the loop; loop variable types
   and ranges.
6. **Tests.** Does a test fail without the change and cover the boundary cases from step 4?

Search the diff for these tokens and inspect each hit: `auto `, `for (`, `std::shared_ptr<`, `std::move`, `std::string
`, `std::vector<`, `[=]`, `[&]`, `throw`, `new `, `malloc`, `static_cast`, `(int)`, `reinterpret_cast`, `const_cast`,
`catch`, `mutex`, `static `, `TODO`, `#define`.

## Mandatory requirements

### Ownership and lifetime (Coverity RETURN_LOCAL, USE_AFTER_FREE, INVALIDATE_ITERATOR, RESOURCE_LEAK)

- Do not return or store, or capture in a closure that outlives it, anything that only refers to another object (a
  reference, pointer, iterator, or non-owning view of any type) when the referred object is a local, a temporary, or an
  element of a container that may be resized or destroyed. Check views created from a temporary owner and iterators
  kept across a container modification.
- Every allocation, handle, file, lock, and mapping is released on all paths, unless it is deliberately kept for the
  process lifetime; use RAII. Raw `new`, `delete`, `malloc`,
  and `free` need a strong reason; prefer containers, smart pointers, or the project's owning buffer types.
- A holder that only observes an object it does not own (a back-pointer, a cache, a registry) uses a non-owning or
  weak reference when a strong one would keep the object alive unintentionally or form a reference cycle. Strong
  references stay where the holder is meant to own the object.
- A view or borrowed handle states the object whose lifetime it depends on. Per-call data is passed explicitly, not
  through thread-local or global state, unless the state is intentionally per-thread.
- Do not use a moved-from object in a way that assumes its value or has a precondition the move may have broken;
  assigning, destroying, or calling operations without preconditions (such as `clear()`) is fine. A forwarding
  reference is passed on with `std::forward`, not `std::move`.

### Initialization and object invariants (Coverity UNINIT_CTOR, UNINIT, UNCAUGHT_EXCEPT)

- Every member of fundamental, pointer, or enum type is initialized in its declaration (`size_t m_size = 0;`,
  `T* m_ptr = nullptr;`) or in the constructor initializer list, including members added to classes with several
  constructors; members with a default constructor need no initializer. Initializer order follows declaration order.
  Locals of those types are initialized at the declaration.
- A class that can be deleted through a base pointer has a `virtual` destructor; other polymorphic bases have a
  `virtual` or a protected non-virtual destructor.
- Destructors and `noexcept` functions do not throw. Give cleanup a non-throwing path rather than wrapping a throwing
  call in `catch (...)`. `noexcept` is correct only if the body cannot throw or a failure is deliberately fatal.
- Do not call a virtual function during construction or destruction when the result depends on dispatch to a
  more-derived override, and do not make unqualified pure-virtual calls there. A framework hook that a base class
  documents as called at the end of a derived constructor (for example a validation step) is intentional and stays.

### Null, bounds, and numeric safety (Coverity NULL_RETURNS, FORWARD_NULL, OVERRUN, INTEGER_OVERFLOW, BAD_SHIFT)

- Results that can be null or empty (lookups, casts, `lock()` of a weak pointer, optional values) are checked before
  use. Do not check a pointer after dereferencing it. Do not add a null check for a value the caller guarantees; assert
  the guarantee instead.
- Indexing with `operator[]` or `data()` is preceded by a size or range check when the index depends on input. Empty
  containers, zero-size tensors or arrays, and scalar shapes are handled before `front()`, `back()`, or `begin()` is
  dereferenced.
- Arithmetic on sizes, offsets, and element-count products uses a type that cannot overflow for valid inputs, or checks
  overflow before the operation, with the project's overflow-checked helpers if they exist (search the utility headers
  before writing one). A product that feeds an allocation or index is the typical defect. Integer division and modulo
  guard zero; floating point division follows the operation's numerical contract.
- No unintended comparison or subtraction of mixed signed and unsigned types (`size_t - int`, `i < v.size() - 1` on an
  empty `v`); sizes that can exceed the range of `int` are not stored in `int`. Narrowing conversions are explicit
  (`static_cast`, not C-style casts) and range-checked where the value is not known to fit.
- Shift counts are below the bit width of the promoted operand type. Bit manipulation whose result depends on the sign
  uses fixed-width unsigned types.
- Sub-byte and custom element types (4-bit, 3-bit, 8-bit float, bfloat): byte sizes come from the type's own size
  helper, not from `elements * bits / 8`; values of dynamic or undefined element type are checked before use.
- Floating point: no `==` to test approximate equality of computed results; exact comparison is correct for exact-zero
  guards, sentinel values, and equality an operation requires. Conversions between float formats consider NaN,
  infinity, subnormals, signed zero, and double rounding.
- `reinterpret_cast` and pointer arithmetic need an alignment and aliasing justification (use `std::bit_cast` for type
  punning); `const_cast` to modify an object that was defined `const` is a defect; `memcpy` and `memset` are only for
  trivially copyable types and use `sizeof` of the right object.

### Errors and exceptions (Coverity CHECKED_RETURN)

- In runtime code, errors are raised through the project's assertion and throw macros (follow the macro used in the
  surrounding code and its shape-inference variant where one exists), not by throwing standard exception types directly
  or through legacy macros; a standard exception type is fine where an interface requires it or the macros are not
  available. Messages name the violated condition and the offending values; do not repeat values the macro already
  prints.
- Return values of functions that report failure (status, `bool`, `optional`, `error_code`, stream state, `fread`) are
  checked, or explicitly ignored with a reason.
- No empty `catch` and no `catch (...)` that drops the error, except in destructors and documented cleanup paths. Do not
  add a `try`/`catch` only to silence an analyzer.

### Concurrency

- State shared by several requests, streams, or threads is synchronized or read-only after construction.
- Check lock ordering, locks held while calling user callbacks or virtual functions, and a `std::lock_guard` without a
  name (a temporary that unlocks at once).
- Lazy initialization uses `std::call_once` or a function-local static, not a hand-written double-checked flag without
  atomics.

### Tests

- A testable bug fix has a test that fails without it and uses the reported input.
- Cover the boundary cases the change can reach: dynamic and interval dimensions, empty and zero-size inputs, special
  values (`-1`, min, max, NaN, signed zero), embedded NUL in strings, and the element types the change touches.

## Recommendations

### Copies and moves (Coverity AUTO_CAUSES_COPY, COPY_INSTEAD_OF_MOVE, PASS_BY_VALUE)

- `auto x = f();` is fine for a value return. `auto x = obj.accessor();` or `auto x = container[i];` copies when the
  accessor or `operator[]` returns a reference. Expect `const auto&` (or `auto&`) in that case. Read the declaration of
  the callee before deciding; a value return needs no reference.
- Range-for over elements that own memory or are not trivially copyable uses `const auto&` or `auto&`. A plain
  `for (auto e : v)` copies each element, and `for (auto [k, v] : map)` copies the pair; use `const auto& [k, v]`.
- Structured bindings and generic lambda parameters (`[](auto s)`) copy by default; use `const auto&`.
- A large or memory-owning value (string, container, map, callable, shape or tensor-like type) passed by value to a
  function that only reads it: take `const T&` (or a non-owning view where one exists). If the function stores it, take
  by value and `std::move` it into the member (constructors and setters).
- The last use of an lvalue (a local or by-value parameter) that is passed on or stored is `std::move`d: `m_x =
  std::move(x);`, `vec.push_back(std::move(item));`, `return Result{std::move(a), std::move(b)};`. Do not wrap a
  prvalue temporary or a returned local in `std::move`. Check member initializer lists and `emplace_back` calls.
- Moves that do nothing or hurt: `std::move` on a `const` object (silently copies), and `return std::move(local);`
  (blocks copy elision).
- Captures: `[=]` and `[x]` copy each captured object into the closure; capture large objects by move (`[x =
  std::move(x)]`) or by reference when the closure does not outlive them. `[=]` also captures `this` implicitly
  (deprecated); write `[this]` when that is the intent.
- Return containers and similar values by value; do not return `const` values. Do not build a temporary only to copy it
  into its final object when the data can be written in place.
- In loops: hoist containers and strings that are rebuilt each iteration; `reserve` before `push_back` when the size is
  known; `emplace_back` for construct-in-place.
- A class with a user-defined destructor, copy, or move has a deliberate policy for the others (rule of five). Copying a
  polymorphic type through a base value slices it.

### Ownership in signatures

- A `std::shared_ptr<T>` parameter is justified only by storing or sharing it. Otherwise take `const T&`, `T&`, or a raw
  pointer.
- `std::unique_ptr` for sole ownership; create shared objects with `std::make_shared`.

### Language and library practices

- `const` on everything not modified (locals, parameters, member functions); `constexpr` for constants and tables
  (`inline constexpr` in headers, `static constexpr std::array`) instead of `#define`, function-local statics, or
  `const char*` arrays.
- `nullptr`, not `0` or `NULL`; `enum class` for new enums; `using`, not `typedef`; `static_cast` and friends, not C
  casts. Single-argument constructors are `explicit` unless implicit conversion is intended; overrides use `override`
  without repeating `virtual`; classes not meant for inheritance may be `final`.
- Prefer `if constexpr` for body-level dispatch when it is equivalent to `enable_if` or tag dispatch; keep constraints
  (`requires` or `enable_if`) that decide overload participation, detection, or specialization selection. Use the
  project's variant-visitor helper for `std::visit` if it exists, and structured bindings and `if`/`switch`
  initializers where they narrow scope.
- Standard algorithms where they state the intent (`std::any_of`, `std::find_if`, `std::copy_n`, `std::equal`,
  `std::iota`, `std::fill_n`), including their range versions.
- Prefer C++20 facilities where they replace manual code: `std::bit_cast` for type punning, `std::span` for
  pointer-and-size pairs, `contains()` for membership tests, `starts_with` and `ends_with` for prefix and suffix checks,
  `std::erase_if` for conditional erasure, and `std::cmp_*` for intended mixed signed and unsigned comparison.
- `std::string_view` for read-only strings, `std::filesystem::path` or the project's path type for paths,
  `std::optional` instead of sentinel values and out parameters, `std::array` for fixed sizes. No `std::endl` in loops.
- No inheritance from STL containers and no `using namespace` in headers. Add declarations to `std` only where the
  standard permits it, such as specializations of standard templates for program-defined types.
- A `switch` over an enum handles every enumerator or has a deliberate `default`; intended fall-through is marked
  `[[fallthrough]]`.
- No shadowing of members, parameters, or outer locals. Remove unused variables, includes, and private functions; leave
  unused parameters unnamed.
- Macros only for what the language cannot express (source location, stringification, visibility, conditional
  compilation, platform differences); arguments are
  parenthesized and evaluated once.
- New status-returning APIs are `[[nodiscard]]`. Validation already done by an earlier layer is not repeated, and
  unreachable error branches are not added.
- Locals are declared at first use, in the narrowest scope (`if (auto it = ...; it != end)`).

### Code quality (SonarQube-style)

- Changed functions longer than about 60 lines or nested more than three levels deep: ask for a named helper or early
  returns. Long boolean conditions get a named variable.
- Identical branches, duplicated or always-true conditions, and code after `return` or `throw` (Coverity DEADCODE,
  IDENTICAL_BRANCHES). In copy-pasted blocks, check that every occurrence was edited consistently (COPY_PASTE_ERROR).
- Redundant code: `.size() > 0` before a range-for, a null check before `delete`, an `else` after `return`, a namespace
  qualification the enclosing namespace already provides (`a::b::T` inside `namespace a::b`) unless it resolves hiding
  or an ambiguity, or deliberately blocks ADL for a function call.
- Parameter lists longer than about six, boolean flag parameters, and output parameters: consider a struct, an enum, or
  a return value.
- Magic numbers in logic get a named `constexpr`; hard-coded paths, device names, and sizes need a named constant and a
  reason.
- Commented-out code, unused functions, and `TODO` without a ticket reference.
- Similar logic across operator versions, reference implementations, passes, or plugins: ask for a shared helper or base
  class, and first search the utility headers for an existing helper before accepting a new one.
- For each new mutex, atomic, or function-local `static`, name the data it protects and check that the lock scope is the
  narrowest correct one. Question locks in code that runs per operator or per request.

### Headers, namespaces, and includes

- Non-trivial non-template function bodies live in the source file; header-inline bodies are for trivial or
  `constexpr` members and for code that must be visible for template instantiation or inlining.
- Headers include only what they need, forward declare where possible, and do not expose third-party types.
- Read-only text and contiguous-data parameters in new signatures are non-owning views, not owning copies.
- New code uses nested one-line namespaces (`namespace a::b {`) that follow the component's existing names; tests live
  in the component's test namespace; names are singular like existing ones; no legacy namespaces from older APIs.
- Project headers are included with quotes; each file includes what it uses and nothing else.
- Helpers local to one `.cpp` have internal linkage (anonymous namespace or `static`); a generic utility lives in a
  generic namespace, not in the
  feature that first needed it.

### Test style

- Parameterize with value-parameterized or typed tests instead of loops over cases; compare containers with gtest
  matchers; assert exceptions with the project's exception-assertion macros, not `try`/`catch`; use the shared test
  fixtures and builders where they exist.
- Test names are meaningful and use one style; comments do not repeat the name.

### Comments

- Comments state the non-obvious why in one short line. Remove comments that restate code, long explanatory blocks, and
  long doxygen blocks on internal code. Public headers keep concise doxygen.
