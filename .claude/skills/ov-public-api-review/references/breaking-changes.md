# Compatibility Change Catalog

Match each changed declaration or contract to a section. "Strict" items can raise the verdict to Medium or High;
"Hint" items are advice only. Report an item only after a mechanism and an affected consumer are shown; otherwise
report it as a risk.

## 1. Source compatibility (strict)

Existing client code stops compiling or changes meaning.

- **Removed, renamed, or moved** declaration, alias, namespace, or header.
- **Changed signature:** parameter count, type, constness, reference or pointer form, return type, template parameters
  or defaults, exception specification, `constexpr`, `explicit`.
- **Overload set changes:** a new overload can make existing calls ambiguous (braced initializers, `nullptr`, literals,
  implicit conversions); a removed one changes resolution.
- **Default arguments** added, removed, or changed.
- **Access and qualifier changes:** public to protected, added `final`, `= delete`, removed virtual, type made
  non-copyable or non-movable, removed implicit conversion, constructor made `explicit`.
- **Inheritance changes:** removed or reordered base, changed access, a new member that hides an inherited one.
- **Enumerations:** removed or renamed enumerators; an added enumerator breaks exhaustive `switch` under
  warnings-as-errors.
- **Macros and constants:** renamed, removed, or changed value or type.
- **Header requirements:** the header needs a language standard newer than the project baseline, a new include path, or
  a new third-party header, or it no longer provides a transitive include that clients relied on.
- **Visibility:** an export macro removed from, or missing on, an out-of-line symbol that clients call. Symbols are
  hidden by default, so unchanged client source fails to link after a rebuild.

## 2. Binary compatibility

### 2a. C API (strict)

Treat the C API as a binary-compatibility boundary.

- Changed struct layout, function signature, enumerator values, or calling convention.
- Changed ownership or lifetime rules of returned handles and buffers.
- Removed or renamed exported functions.

### 2b. C++ API (hint only)

C++ binary compatibility is not a project guarantee. Report these as hints with `Hint` and never as blockers. They show
where a change makes already built clients fail or behave inconsistently.

- **Layout:** added, removed, or reordered data members; changed member types, alignment, or size of a type that
  clients allocate, embed, or pass by value; changed base classes.
- **Virtual interface:** added, removed, reordered, or re-signed virtual functions; changed destructor virtualness.
- **Symbols:** a changed mangled name (namespace, parameter types, constness, exception specification); a function moved
  between exported and header-inline.
- **Code compiled into clients:** a changed body of a header-inline function, template, `constexpr` function, or
  default argument. Old clients keep the old code, so old and new behavior can coexist.
- **Standard-library types** added to exported signatures or layouts.

## 3. Behavioral compatibility (strict)

The same call with the same input gives a different result.

- **Defaults:** changed default of a configuration key, flag, or environment variable; changed automatic selection.
- **Results:** changed return values, ordering, output naming, rounding, precision, or numerical results.
- **Error behavior:** input that was accepted is now rejected (or the reverse); new exception types or conditions; an
  error turned into a warning or a silent fallback.
- **Lifetime and ownership:** who releases a returned object, how long a returned view or pointer stays valid, whether
  a result is a copy or an alias.
- **Concurrency:** thread-safety, reentrancy, blocking behavior, the thread and order in which callbacks run,
  cancellation.
- **Resource contracts:** complexity, memory footprint, allocation behavior, or latency that is documented or widely
  relied on.
- **Side effects:** files, caches, logging, global state, environment variables.
- **Configuration keys:** changed meaning, accepted values, mutability, or supported devices of an existing key.

## 4. Data and format compatibility (strict)

- Serialized models, blobs, and config files: fields or versions an older reader cannot read, artifacts an
  older writer produced that the new reader rejects, changed field meaning or order.
- Caches: check the documented guarantee first. Cache content may differ between releases and be invalidated, so a
  rejected or recompiled entry is not a break. Report stale data that is reused or misread, such as a changed layout
  or meaning under an unchanged key or version, and a cache a feature documents as portable.
- Renamed keys or attributes in text, XML, or JSON formats; changed magic numbers or version checks.

## 5. Implementer compatibility (strict)

Applies to interfaces that third parties implement or extend (plugins, extensions, frontends, callbacks).

- An added pure virtual function, or an existing virtual made pure.
- A changed virtual signature, or a changed rule about which function must call which.
- A new mandatory entry point, registration, property, or capability.
- Changed lifecycle or call order, threading or context of callbacks, preconditions and postconditions, allowed
  exceptions, or ownership of arguments.
- A removed protected helper that derived classes use, or a new base member whose name collides with a derived member.

## 6. Binding and packaging compatibility (strict)

- A public C++ change has a matching decision for the C, Python, and JavaScript APIs; wrappers
  agree on defaults, exceptions, and lifetimes.
- Changed installed header set or paths, exported target names, library names or versions, package configuration files,
  or version macros.
- Documentation and specifications are updated: property and operation docs, deprecation and migration notes.

## 7. Surface growth (review)

Additive changes are not breaks but are long-term commitments. For each new public declaration check:

- An external consumer needs it; it cannot be developer API or private.
- It does not duplicate an existing capability.
- Its name and semantics are documented and stable, and a test uses it only through the public API.
- It does not expose implementation types, third-party types, algorithm choices, internal identifiers, or
  device-specific tuning that would block later changes.

## Design smells (hint)

- Public data members or public structures that grow by adding fields.
- Long parameter lists or boolean flags that grow by appending parameters.
- An interface with many responsibilities that implementers must all follow.
- Non-trivial logic inline in headers.
- Behavior selected by hidden global state or environment variables.
