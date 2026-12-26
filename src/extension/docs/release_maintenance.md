# Release maintenance

One extension binary and one source snapshot correspond to exactly one
OpenVINO release. The contract between the extension and OpenVINO is a
per-release source-level contract, not a cross-release binary freeze: the
extension is rebuilt for every release, so the types of `gpu_extension_api.hpp`
may change between releases. The only persistent surfaces are `extension_abi.h`
(the C ABI handshake) and the `ve<N>` operation versions (IR). The `external_op`
attribute encoding is not persistent: it exists only inside GPU compiled models,
which are bound to the runtime build.

| Dimension | Rule | Enforced by |
|---|---|---|
| OV major.minor | Same as the host | handshake |
| OV patch | Same on Linux (SONAME `libopenvino.so.<soversion>`; the extension library has the same suffix, `ov_add_library_version` is called unconditionally and `ENABLE_LIBRARY_VERSIONING` decides) | loader, `check_exports.py` |
| Cross-release compatibility window | None: no compatibility mode. A library built for another release is refused (SONAME, OpenVINO version, C ABI, toolchain) instead of being half-supported | handshake + `check_exports.py` |
| C ABI | Single-component MAJOR, bumped by any layout change (no field is appended without it: the host requires the exact `struct_size` and `static_assert` freezes the layout) | handshake |
| GPU SPI | No version macro and no negotiation field: `GpuExtension::bind()` receives one `IGpuExtensionRegistry` holding both registries (`IGpuKernelRegistry`, `IGpuPassRegistry`) and the SPI is the one of the release the extension is built for. An extension built for another release is refused before any SPI type is used | handshake, `GpuExtension::bind()` |
| Toolchain | C++ ABI flags fingerprint must match | handshake |
| Op semantics | `ve<N>`, independent from all of the above | `ops.yaml` |

## N-1 support: a release branch per release

Each release branch carries its own source: `master` targets master OV, `extension/releases/<N>` targets OV N and
`extension/releases/<N-1>` targets OV N-1, each built against the SDK of its own release. Every source of the tree,
`src/gpu/binder/` and the tests included, is written against **exactly one SPI**: the SPI has no version macro, so no
source carries a version conditional (R9, enforced by `check_purity.py`). On a release branch the SPI is the release's
own, so the branch keeps neither a snapshot of an older SPI nor a simulation of the adaptation to it.

## What a release branch accepts

Here `<N>` is the newest released version (the "N-1" of the extension design, whose N is the next release on
`master`). The same operation can be added on two different branches, and each of them has its own condition: on `master` it
is a release feature, on the release branch of that release it is a backport that the release owner approves.

| Branch | Accepts | Refuses |
|---|---|---|
| `master` | A new operation (or a change of existing semantics under a new `ve<N>`), a new SPI field, a new pass slot, a fix | — |
| `extension/releases/<N>` | Fixes; a backport the release owner approves, **including a new operation**, provided it needs no OpenVINO-side change | A new operation that needs a change outside `src/extension/` (an SPI type or field, an `external_op` behaviour, `ArgKind`): that change belongs to the next release |
| `extension/releases/<N-1>` | Fixes only: a correction of an operation or of the library that already ships in that release, cherry-picked from the branch of a newer release or written there directly | A new operation: this branch carries only the operations added while its release was the current one |

Consequences:

- A change of the SPI layout (any field or type of `gpu_extension_api.hpp`) is made on `master` and is never backported: it ships with the next release; no release branch carries it as an adaptation, because a release branch is built against the
  SDK of its own release and the SPI has no version macro (see above).
- An operation that also needs a new OpenVINO-side change is never added to a release branch: the OpenVINO side of the
  change always comes from the next release, so the operation waits for it (it is developed on `master` and released
  with the release that carries both).
- A fix is accepted on every supported branch, because it changes no contract between the extension and its release.

## Branches

| Branch | Content | Build | Support |
|---|---|---|---|
| `master` | `src/extension/` for master OV | in-tree, `ENABLE_OV_RUNTIME_EXTENSION=ON` | features, new ops, SPI changes |
| `extension/releases/<N>` (fork) | snapshot at the release tag + backports | standalone against official N SDK | fixes, approved new ops (no OpenVINO-side change) |
| `extension/releases/<N-1>` | same | standalone against official N-1 SDK | fixes only (see "What a release branch accepts") |
| older | frozen | — | EOL |

Backports only touch `src/extension/**`, use `git cherry-pick -x`, keep
adaptations in a separate `[ext-backport-adapt]` commit and never add OpenVINO
version conditionals: on a release branch the SPI is the release's own, so the
adapted source stays free of `#if` on a version.
