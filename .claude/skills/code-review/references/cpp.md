# C++ Review

Applies to every changed `*.cpp`, `*.hpp`, `*.h`, and `*.inl` file, together with the owning component reference. The
baseline is C++17; do not require C++20 or flag C++17 features. Formatting, naming (ncc), and clang-format are enforced
by tooling, see `ov-ensure-coding-style`; do not report them here.

Most of OpenVINO core has no clang-tidy configuration, and a nightly Coverity scan (`.github/workflows/coverity.yml`)
reports what review misses. Treat the analyzer defect classes below as part of the review, not as follow-up work.

## How to review the code

Read each changed function in full, then walk it with these questions. Report a finding only when the pattern is in
changed or newly reachable code and the consequence is real: wrong result, crash, leak, avoidable cost on a hot path, or
an analyzer defect the team would have to fix.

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

## Copies and moves (Coverity AUTO_CAUSES_COPY, COPY_INSTEAD_OF_MOVE, PASS_BY_VALUE)

- `auto x = f();` is fine for a value return. `auto x = obj.get_shape();` or `auto x = container[i];` copies when the
  accessor returns a reference. Expect `const auto&` (or `auto&`) for accessors that return by reference, such as
  `get_partial_shape()`, `get_shape()`, `get_element_type()`, `get_rt_info()`, and map or vector elements. Check the
  declaration of the callee before deciding; a value return needs no reference.
- Range-for over non-trivial elements uses `const auto&` or `auto&`. A plain `for (auto e : v)` copies each element, and
  `for (auto [k, v] : map)` copies the pair; use `const auto& [k, v]`.
- Structured bindings and generic lambda parameters (`[](auto s)`) copy by default; use `const auto&`.
- A large object passed by value (`std::string`, `std::vector`, `Shape`, `PartialShape`, `std::map`, `ov::AnyMap`,
  `std::function`) to a function that only reads it: take `const T&` (or `std::string_view` for strings). If the
  function stores it, take by value and `std::move` it into the member (constructors and setters).
- The last use of a local, a by-value parameter, or a temporary that is passed on or stored is `std::move`d: `m_x =
  std::move(x);`, `vec.push_back(std::move(item));`, `return Result{std::move(a), std::move(b)};`. Check member
  initializer lists and `emplace_back` calls.
- Wrong moves: `std::move` on a `const` object (silently copies), on a returned local (`return std::move(local);` blocks
  copy elision), on a value used again later (use after move), or on a forwarding reference (use `std::forward`). After
  a move the source is only assigned or destroyed.
- Captures: `[=]` and `[x]` copy each captured object into the closure; capture large objects by move (`[x =
  std::move(x)]`) or by reference when the closure does not outlive them. `[=]` also captures `this` implicitly
  (deprecated in C++20); write `[this]` when that is the intent.
- Return containers and shapes by value; do not return `const` values or references to locals. Do not build a temporary
  only to copy it into a `Tensor`, `Constant`, or vector when the data can be written in place.
- In loops: hoist containers and strings that are rebuilt each iteration; `reserve` before `push_back` when the size is
  known; `emplace_back` for construct-in-place.
- A class with a user-defined destructor, copy, or move has a deliberate policy for the others (rule of five). Copying a
  polymorphic type through a base value slices it.

## Ownership and lifetime

- A `std::shared_ptr<T>` parameter is justified only by storing or sharing it. Otherwise take `const T&`, `T&`, or a raw
  pointer; a function that only reads a node takes `const Node&`.
- `std::unique_ptr` for sole ownership; `std::weak_ptr` when holding an object (node, constant, tensor, model) would
  extend its lifetime or create a cycle. Create shared objects with `std::make_shared`.
- Do not return, store, or capture references, `string_view`s, `span`s, or pointers to locals, temporaries, or to
  elements of a container that may be resized or destroyed (Coverity RETURN_LOCAL, USE_AFTER_FREE, INVALIDATE_ITERATOR).
  Check a `string_view` built from a temporary string.
- Raw `new`, `delete`, `malloc`, and `free` need a strong reason; prefer containers, smart pointers, or
  `ov::AlignedBuffer`. Every allocation, handle, file, mutex, and mapping is released on all paths (RESOURCE_LEAK); use
  RAII.
- A view or borrowed handle states the object whose lifetime it depends on. Pass data explicitly, not through
  thread-local or hidden global state.

## Initialization and object invariants (Coverity UNINIT_CTOR, UNINIT)

- Every member is initialized in its declaration (`size_t m_size = 0;`, `T* m_ptr = nullptr;`) or in the constructor
  initializer list, including members added to classes with several constructors. Initializer order follows declaration
  order.
- Locals are initialized at the declaration, declared at first use, in the narrowest scope (`if (auto it = ...; it !=
  end)`).
- Single-argument constructors are `explicit`; base classes with virtual functions have a `virtual` destructor (or are
  `final`); overrides use `override` without repeating `virtual`; classes not meant for inheritance are `final`.
- Destructors and `noexcept` functions do not throw (Coverity UNCAUGHT_EXCEPT). Give cleanup a non-throwing path rather
  than wrapping a throwing call in `catch (...)`. `noexcept` is correct only if the body cannot throw.
- No virtual calls from constructors or destructors.

## Null, bounds, and numeric safety

- Results of lookups, casts, and `lock()` (`as_type_ptr`, `dynamic_pointer_cast`, `find`, `weak_ptr::lock`) are checked
  before use (Coverity NULL_RETURNS, FORWARD_NULL, REVERSE_INULL). Do not check a pointer after dereferencing it. Do not
  add a null check for a value the caller guarantees; assert the guarantee instead.
- Indexing with `operator[]` or `data()` is preceded by a size or range check when the index depends on input. Empty
  containers, zero-size tensors, and scalar shapes are handled before `front()`, `back()`, or `begin()` is dereferenced.
- Arithmetic on sizes, offsets, and shape products uses `size_t` and checks overflow before the operation
  (`ov::util::mul_overflow` and related helpers); a product that feeds an allocation or index is the typical defect
  (Coverity INTEGER_OVERFLOW, OVERRUN). Division and modulo guard zero.
- Signed and unsigned: no comparison or subtraction of mixed types (`size_t - int`, `i < v.size() - 1` on an empty `v`);
  no sizes in `int`. Narrowing conversions use `static_cast` after a range check, never C-style casts (SIGN_EXTENSION,
  NEGATIVE_RETURNS, SIZEOF_MISMATCH).
- Shift counts are below the bit width and the operand is unsigned (BAD_SHIFT). Bit manipulation uses fixed-width
  unsigned types.
- Sub-byte and custom element types (i4, u4, u3, f8, bf16): sizes come from `element::Type` and `get_byte_size()`, not
  `elements * bits / 8`; tensors of dynamic or undefined element type are checked before use.
- Floating point: no `==` on computed values; conversions between float formats consider NaN, infinity, subnormals,
  signed zero, and double rounding.
- `reinterpret_cast` and pointer arithmetic need an alignment and aliasing justification; `const_cast` to modify is a
  defect; `memcpy` and `memset` are only for trivially copyable types and use `sizeof` of the right object.

## Errors and exceptions

- Raise errors with `OPENVINO_THROW`, `OPENVINO_ASSERT`, `NODE_VALIDATION_CHECK`, or, in shape inference,
  `NODE_SHAPE_INFER_CHECK` (it prints the input shapes, so do not repeat them). No raw `throw std::...` or legacy
  `IE_THROW`. Messages name the violated condition and the offending values.
- Return values of functions that report failure (status, `bool`, `optional`, `error_code`, stream state, `fread`) are
  checked (Coverity CHECKED_RETURN). New status-returning APIs are `[[nodiscard]]`.
- No empty `catch`, no `catch (...)` that drops the error, no exceptions for normal control flow in hot paths; catch by
  const reference. Do not add a `try`/`catch` only to silence an analyzer.
- Validation already done by an earlier layer (model validation, shape inference) is not repeated, and unreachable error
  branches are not added.

## Language and library practices

- `const` on everything not modified (locals, parameters, member functions); `constexpr` for constants and tables
  (`inline constexpr` in headers, `static constexpr std::array` or `ov::util::make_array`) instead of `#define`,
  function-local statics, or `const char*` arrays.
- `nullptr`, not `0` or `NULL`; `enum class` for new enums; `using`, not `typedef`; `static_cast` and friends, not C
  casts.
- `if constexpr` instead of `enable_if` or tag dispatch; `ov::util::VariantVisitor` for `std::visit`; structured
  bindings and `if`/`switch` initializers where they narrow scope.
- Standard algorithms where they state the intent (`std::any_of`, `std::find_if`, `std::copy_n`, `std::equal`,
  `std::iota`, `std::fill_n`). `std::accumulate` with a non-fundamental accumulator copies it on each iteration.
- `std::string_view` for read-only strings, `std::filesystem::path` or `ov::util::Path` for paths, `std::optional`
  instead of sentinel values and out parameters, `std::array` for fixed sizes. No `std::endl` in loops.
- No inheritance from STL containers, no `using namespace` in headers, no specializations in `std`.
- A `switch` over an enum handles every enumerator or has a failing `default`; intended fall-through is marked
  `[[fallthrough]]`.
- No shadowing of members, parameters, or outer locals. Remove unused variables, includes, and private functions; leave
  unused parameters unnamed.
- Macros only for what the language cannot express (source location, stringification, visibility); arguments are
  parenthesized and evaluated once.

## Code quality (SonarQube-style)

- Changed functions longer than about 60 lines or nested more than three levels deep: ask for a named helper or early
  returns. Long boolean conditions get a named variable.
- Identical branches, duplicated or always-true conditions, and code after `return` or `throw` (Coverity DEADCODE,
  IDENTICAL_BRANCHES). In copy-pasted blocks, check that every occurrence was edited consistently (COPY_PASTE_ERROR).
- Redundant code: `.size() > 0` before a range-for, a null check before `delete`, an `else` after `return`.
- Parameter lists longer than about six, boolean flag parameters, and output parameters: consider a struct, an enum, or
  a return value.
- Magic numbers in logic get a named `constexpr`; hard-coded paths, device names, and sizes need a named constant and a
  reason.
- Commented-out code, unused functions, and `TODO` without a ticket reference.
- Similar logic across operator versions, reference implementations, passes, or plugins: ask for a shared helper or base
  class, and first search for an existing helper (`ov::util::*`, `make_tensor_of_value`, `Dimension` operators) before
  accepting a new one.

## Concurrency

- For each new mutex, atomic, or function-local `static`, name the data it protects and check that the lock scope is the
  narrowest correct one. Question locks in code that runs per operator or per request.
- State shared by several requests, streams, or threads is synchronized or read-only after construction.
- Check lock ordering, locks held while calling user callbacks or virtual functions, and a `std::lock_guard` without a
  name (a temporary that unlocks at once).
- Lazy initialization uses `std::call_once` or a function-local static, not a hand-written double-checked flag.

## Headers

- Non-trivial function bodies live in the source file; header-inline bodies are for trivial or `constexpr` members.
- Headers include only what they need, forward declare where possible, and do not expose third-party types.
- Read-only text and contiguous-data parameters in new signatures are non-owning views, not owning copies.

## Namespaces and includes

- New code uses nested one-line namespaces (`namespace ov::op::v0 {`); tests live in `ov::test`; names are singular like
  existing ones (`ov::pass`, `ov::op`). No `ngraph`.
- OpenVINO includes use quotes; each file includes what it uses and nothing else; headers forward declare instead of
  including heavy headers.
- Helpers local to one `.cpp` are in an anonymous namespace; a generic utility lives in a generic namespace, not in the
  feature that first needed it.

## Tests

- Parameterize with `TEST_P` or typed tests instead of loops over cases; compare containers with gtest matchers; assert
  exceptions with `OV_EXPECT_THROW` and `OV_ASSERT_NO_THROW`, not `try`/`catch`. Operator type-prop tests use
  `TypePropOpTest` and `make_op`.
- A bug fix has a test that fails without it and uses the reported input.
- Cover dynamic and interval dimensions, empty and zero-size inputs, special values (`-1`, min, max, NaN, signed zero),
  embedded NUL in strings, and every supported element type the change touches.
- Test names are meaningful and use one style; comments do not repeat the name.

## Comments

- Comments state the non-obvious why in one short line. Remove comments that restate code, long explanatory blocks, and
  doxygen on internal code (see `ov-trim-comments`). Public headers keep concise doxygen.
