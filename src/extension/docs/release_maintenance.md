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

A release branch adds an operation, a fix or a backport only; a change of the SPI layout is made on `master` and reaches
N-1 only through a new release. Work that does not fit an N-1 branch (a new operation that also needs a new OpenVINO-side
change) waits for the next release.

## Branches

| Branch | Content | Build | Support |
|---|---|---|---|
| `master` | `src/extension/` for master OV | in-tree, `ENABLE_OV_RUNTIME_EXTENSION=ON` | features, new ops |
| `extension/releases/<N>` (fork) | snapshot at the release tag + backports | standalone against official N SDK | fixes, approved new ops |
| `extension/releases/<N-1>` | same | standalone against official N-1 SDK | fixes only |
| older | frozen | — | EOL |

Backports only touch `src/extension/**`, use `git cherry-pick -x`, keep
adaptations in a separate `[ext-backport-adapt]` commit and never add OpenVINO
version conditionals: on a release branch the SPI is the release's own, so the
adapted source stays free of `#if` on a version.
