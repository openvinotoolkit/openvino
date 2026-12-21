# Megakernel host/kernel protocol

What the plugin (the **host**) and a prebuilt whole-model kernel agree on. The numbers in the examples are those of the
Qwen3-4B package (36 layers, hidden 2560, int4 group 128, 8 KV heads of 128, decode and prefill kernels).

The host knows no layer, kind or column. Everything a kernel needs to find its memory is **declared in `model.json`**
and written into memory by the host; the kernel reads it at fixed places it was compiled with.

## 1. Who knows what

```mermaid
flowchart LR
    SPEC["DSL model spec<br/>(layers, weights, state)"] --> GEN["kernel generator"]
    SPEC --> EXP["package exporter"]
    GEN --> ELF["npu*_decode.elf<br/>npu*_prefill.elf"]
    EXP --> MJ["model.json"]
    EXP --> W["weight files + index"]
    MJ --> HOST["plugin (host)"]
    W --> HOST
    ELF --> HOST
    HOST -->|"launch list, tables, KV directory"| NPU["NPU runs the ELF"]
```

- The **kernel** has the layout compiled in: which table word is which weight, where its config fields are, the order of
  its parameters.
- The **exporter** writes the same layout into `model.json` from the same spec.
- The **host** reads `model.json` and builds exactly what it says. It does not check the ELF against the JSON: the
  two agree only because one spec produced both (see [section 10](#10-what-is-not-checked)).

## 2. Layers of the agreement

| # | Agreement | Declared in `model.json` | Host code |
|---|---|---|---|
| A | **Launch ABI**: how the list of parameters reaches the kernel | the ELF carries `npudsl-launch-abi:compiler_list_v1` | `device/launch_abi.hpp`, `device/npu_device.cpp` |
| B | **Parameter list**: the order and role of every parameter of a launch | `kernels.<k>.params`, `kernels.<k>.config` | `manifest/kernel.cpp`, `bindKernel()` in `contracts/per_buffer/per_buffer_contract.cpp` |
| C | **Tables**: the words the kernel reads to find weights and state | `resources`, `tables` | `manifest/resources.cpp`, `PerBufferContract` constructor |
| D | **KV cache**: pages and the directory that finds them | `pools.kv`, `page_directory` resources | `kv_pool.hpp`, `kv_directory.hpp` |
| E | **Step protocol**: config words in, status and logits out | `status`, `limits`, config binds | `PerBufferContract::prepare/armStatus/verifyStatus/readLogits` |

## 3. Package files

| File | Content |
|---|---|
| `model.json` | the manifest (`format: npudsl-model`, `version: 2`) |
| `npu<device>_<kernel>.elf` | the decode and the prefill kernel |
| index file | every tensor of every weight file: file, tensor name, byte offset, byte size |
| `globals.bin` | weights no layer owns: `Embed`, `FinalNorm`, `LmHead`, `LmHeadS`, `LmHeadB`, `RopeCS` |
| `layer_NN.bin` | the weights of layer NN: `InNorm`, `WQkv`, `WQkvS`, `QNorm`, `KNorm`, `WO`, `WOS`, `PostNorm`, `WGU`, `WGUS`, `WD`, `WDS` |

Every tensor starts at a multiple of 4096 bytes inside its file (`kWeightAlignment` in `package/package.cpp`). The same
alignment is applied to the memory arena the host allocates for each file, so **offset in the file = offset in
memory**.

Index lines (layer 0, bytes): `InNorm 0 5120`, `WQkv 8192 7864320`, `WQkvS 7872512 245760`, ... Each offset is the
previous offset plus its size, rounded up to 4096.

## 4. Weights in device memory

`Package` allocates **one arena per weight file** (the globals, then each layer) and reads the file into it:

```text
arena of layer_05.bin  (device memory, base B5)
 +0        InNorm
 +8192     WQkv       <- address B5 + 8192
 +7872512  WQkvS
 ...
```

- `Package::weight(i)` is the pointer of weight `i` of the manifest; `Package::global(name)` is a global by name.
- Weights are read-only and shared by every request of a compiled model.
- A kernel never receives a weight address as a launch parameter, except the **globals** (they are parameters with role
  `global`). Layer weights are reached through the layer table.

## 5. The launch (A and B)

### 5.1 Launch list (ABI `compiler_list_v1`)

The NPU compiler launches the kernel as an `ExternalKernel` with one input, the **launch list**, in u64 words:

```text
word 0        N, the number of parameters
word 1 + i    the device address of parameter i      (i = 0 .. N-1)
```

Buffers the kernel reads or writes directly are **not** graph tensors (a SHAVE that touches an `ExternalKernel` graph
tensor address faults); they are reached through this list.

### 5.2 Parameter order

```text
parameter 0         config block
parameter 1 .. P    the manifest's kernels.<k>.params, in array order
parameter P + 1     status area
```

N = P + 2 (`KernelDesc::launchParameters`). The role of each manifest parameter says where its memory comes from:

| role | memory | owner |
|---|---|---|
| `table` | words the host writes once at session creation (section 6) | session |
| `global` | a weight no layer owns, by name | package |
| `scratch` | working memory, shared by all sessions, nothing in it outlives a launch | package |
| `io` | buffer the host writes or reads: `logits`, `token_out`, and `input:<port>` (an input of the model, section 5.4) | session |
| `const` | `bytes` of one repeated 16-bit value `fill_u16` (f16 1.0 is `0x3C00`) | session |

Qwen3-4B decode kernel:

| index | name | role | bytes |
|---|---|---|---|
| 0 | config block | | 12 |
| 1 | `LTab` | table | 4032 |
| 2-7 | `Embed`, `FinalNorm`, `LmHead`, `LmHeadS`, `LmHeadB`, `RopeCS` | global | |
| 8 | `Logits` | io (`logits`, f32) | 607744 |
| 9 | `TokenOut` | io (`token_out`, u32) | 4 |
| 10-18 | `H`, `HMid`, `Best`, `QR`, `Part`, `PartML`, `AttnO`, `GU`, `YDown` | scratch | |
| 19 | status area | | workers x (slot + profile + trace) |

The prefill kernel has the same shape plus an `Ids` io (`input:input_ids`, u32, `max_seq` entries) and larger scratch.

### 5.3 Config block

`config_bytes` bytes (4..4096, multiple of 4; the host allocates at least 64) of 32-bit fields at declared offsets. A
field is either a **bind** (the host writes it before each launch) or a **constant** (`value`, written once when the
kernel is bound):

| bind | meaning | kernel |
|---|---|---|
| `position` | first position of this step | both (required) |
| `token` | the token id of a one-token step | decode |
| `n_tokens` | tokens in this step | prefill |
| `want_logits` | the kernel writes the logits of the last token | optional |

Qwen3-4B decode: `n_layers` (constant 36) at 0, `position` at 4, `token` at 8.

### 5.4 Model inputs

Every input of the model that the kernels read is an `io` parameter with `bind` `input:<port>`, the name of the model's
input port after the colon: the token ids (`input:input_ids`), the embeddings of the tokens (`input:inputs_embeds`), Gemma4's
`per_layer_inputs`. There is no other io bind for an input.

```json
{ "name": "PerLayerIn", "role": "io", "bind": "input:per_layer_inputs", "dtype": "f16", "bytes": 8960 }
```

- `dtype` is `f16`, `f32`, `i32` or `u32`. The decode kernel's `bytes` is one row (so the row has `bytes / sizeof(dtype)`
  elements); the prefill kernel's is a whole number of rows, at least `limits.max_seq` of them.
- The ids, `input:input_ids` (u32), are the one input with its own rules: the prefill kernel has the buffer, the decode kernel
  gets its one id as the config word `token` (no buffer); the host checks each id against the vocabulary. A package takes
  the ids, or only other inputs (the embeddings): then the decode kernel has no `token` field.
- The port is any input of the `ov::Model` whose elements per token (the product of the dimensions after the first two)
  are the row's; the host converts its `f32`, `f16`, `i64`, `i32` or `u32` values to the buffer's dtype. A model without
  the port, or a step whose tensor does not hold `n` rows, is refused.
- Not supported with `pipeline.long_rope` (the session replays the token ids when a sequence grows past `from`, and does not
  keep the rows). With `pipeline.decode_alt` the alternative kernel declares the same inputs as decode.

## 6. Tables (C)

A table is an array of u32 words in device memory. The manifest gives, per table, its size and how the host fills it:

```json
"tables": { "LTab": { "words": 1008,
                      "init":      [[word, value], ...],
                      "addresses": [[word, resource], ...] } }
```

1. All words start at zero.
2. `init`: write `value` into `word` (kind ids, header words, constants). Values fit 32 bits.
3. `addresses`: at `word` write the **64-bit device address** of `resources[resource]`, low word at `word`, high word
   at `word + 1`. Each word is claimed once.

### 6.1 The layer table of Qwen3-4B

One row per layer. A row is `header` words, then 2 words per column:

```text
row words   = header + 2 x columns = 2 + 2 x 13 = 28
row L start = L x 28
```

```text
word  0       kind id of the layer (0: not written, the table starts at zero)
word  1       header word (0 for Qwen3; `init` may set it for other kinds)
word  2 + 2c  address of column c, c = 0 .. 12
```

| c | column | resource |
|---|---|---|
| 0 | `InNorm` | weight of `layer_LL.bin` |
| 1 | `WQkv` | weight |
| 2 | `WQkvS` | weight (scales) |
| 3 | `QNorm` | weight |
| 4 | `KNorm` | weight |
| 5 | `WO` | weight |
| 6 | `WOS` | weight (scales) |
| 7 | `PostNorm` | weight |
| 8 | `WGU` | weight |
| 9 | `WGUS` | weight (scales) |
| 10 | `WD` | weight |
| 11 | `WDS` | weight (scales) |
| 12 | `KvDir` | `page_directory` resource of the layer |

`LTab` = 36 x 28 = 1008 words = 4032 bytes, the `bytes` of the table parameter.

Kernel side: the address of column `c` of layer `L` is the u64 at words `L*28 + 2 + 2c` and `+1`. Host side: for each
`[word, resource]` of `addresses`, `deviceAddress(resource memory)` split in two words.

Variants the same mechanism covers, without a host change:

- **Several kinds of layer** (sliding and full attention, Monarch MLP): a row has the columns of its kind, the kind id
  in word 0 tells the kernel which. Or one table per kind, each with its own rows.
- **Shared KV** (Gemma4, Nano v5): a layer that reuses the cache of an earlier one has the **same resource** in its
  `KvDir` (or state) column, so two rows point at one memory.

## 7. KV cache (D)

### 7.1 Pages

`pools.kv`: `{ page, max_pages, k_bytes, v_bytes }`. A **page** holds `page` positions of one layer:

```text
page memory:  [ K of `page` positions : k_bytes ][ V of `page` positions : v_bytes ]     one contiguous block
```

The kernel finds V at **K address + k_bytes**. The host checks that the device view of a page is contiguous.

Qwen3-4B: `page` 1024, `k_bytes` = `v_bytes` = 1024 x 8 x 128 x 2 = 2 097 152 (f16), `max_pages` 40, so at most 40 960
positions.

The pool knows bytes only, not the element type: an int8 or f16 cache differs in `k_bytes`/`v_bytes` (and where its
scales live, in the page or in a separate `state`); the host does not change.

### 7.2 Page directory (`KvDir`)

One directory per layer, `max_pages x 2` u32 (Qwen3-4B: 40 x 2 x 4 = 320 bytes, the `bytes` of the resource):

```text
KvDir[layer]:   page 0          page 1          page 2          page 3 ...
                [lo , hi ]      [lo , hi ]      [lo , hi ]      [ 0 , 0 ]
                K address       K address       K address       not added
```

- The **host writes** an entry when it adds a page; a kernel **never writes** the directory.
- The kernel computes `page = position / page_size`, reads the entry, and finds K at that address and V at
  `+ k_bytes`.
- Zero means the page does not exist.

### 7.3 Growth and rewind

- Before each step `ensure(position + n)` adds, to **every** layer, the pages that cover the new positions. New pages are
  zeroed (a masked lane must read finite values). More than `max_pages` throws.
- `reset()` (a new conversation) zeroes the pages and every other state; pages stay allocated.
- Rewind to an earlier position (chat history): a **paged** state always holds what is below the position; a **ring**
  (sliding window of `length` positions, read `window` back) holds it while no later position overwrote the window; any
  other state (recurrent) cannot be rewound.

### 7.4 Other state

`resources` of type `state`: `bytes` of memory, zero at the start of a conversation, reached through a table column.
`rewind: none` or `rewind: ring` with `ring {length, window}`.

## 8. One step (E)

```mermaid
sequenceDiagram
    participant S as Session
    participant C as PerBufferContract
    participant N as NPU kernel
    S->>C: prepare(kernel, tokens, n, position, wantLogits)
    Note over C: ensure KV pages; copy token ids (or embeddings)<br/>to the io buffer; write config words
    S->>C: armStatus(kernel)
    Note over C: status word 0 and 2 of every SHAVE = 0xFFFFFFFF
    S->>N: launch (launch list of section 5.1)
    N-->>S: done
    S->>C: verifyStatus(kernel)
    S->>C: readLogits(kernel, count)
```

1. **Kernel choice.** One token goes to the decode kernel, more to the prefill kernel. A request is one launch whatever
   its length: the prefill `input:input_ids` buffer holds `max_seq` tokens or the manifest is refused.
2. **prepare.** `ensure(position + n)`; copy the ids into the `input:input_ids` io (prefill) and the rows of each other
   `input:<port>` into its buffer; write `position`, `token` (first id), `n_tokens`, `want_logits` where the kernel has such
   a field.
3. **Status area.** `workers x (slot_bytes + profile_bytes + trace_bytes)`, `workers = tiles x shaves_per_tile`. Slot of
   SHAVE `w` starts at word `w x slot_bytes / 4`:

   | word | before the launch | after a good launch |
   |---|---|---|
   | 0 | `0xFFFFFFFF` | `status.ok` (Qwen3: 1) |
   | 1 | | detail |
   | 2 | `0xFFFFFFFF` | |

   After the launch every SHAVE's word 0 must equal `status.ok`. If it equals `status.cmx_error` (Qwen3: 3) the SHAVE
   ran out of CMX: word 1 is the bytes needed per tile, word 2 the bytes free at entry. Anything else throws and
   poisons the session.
4. **Logits.** The `logits` io holds `logits_rows` f32 values, final: a model with a soft cap applies it in the kernel
   (`pipeline.logit_softcap` is refused). The host reads the first `min(count, logits_rows)` (at most `limits.model_vocab`
   when the head is padded) and throws on a non-finite value.
5. **Prefill that only fills the cache** (`pipeline.prefill_kv_only`): the last token of a step that needs logits goes
   through decode.

## 9. Fields the host requires

| Field | Rule |
|---|---|
| `format`, `version` | `npudsl-model`, 2 |
| `target.first_kernel_barrier` | required, at most 64; passed to the compiler as `NPU_MAX_COMPILER_BARRIERS` (the kernels use the barriers from this one up) |
| `target.workers` | `tiles x shaves_per_tile` |
| `target.cmx_budget_bytes` | non-zero |
| `kernels.decode`, `kernels.prefill` | `config` with a `position` bind; `params` with a `logits` io |
| `params[].role = table` | the name is in `tables`; `bytes` at least `words x 4` |
| `params[].role = io, bind = logits` | dtype f32, `bytes = logits_rows x 4` |
| `params[].role = io, bind = input:<port>` | in both kernels; dtype f16, f32, i32 or u32; prefill `bytes` = a whole number of decode's rows, at least `max_seq` |
| `params[].role = io, bind = input:input_ids` | prefill kernel only, u32, at least `max_seq` ids; decode has the config bind `token` instead (a package without ids has neither) |
| `tables` | words in range, every word claimed once, `addresses` take two words |
| anything else | refused with the name of the field |

## 10. What is not checked

The host verifies the **manifest against itself** (sizes, ranges, duplicates, references). It cannot verify that the
manifest agrees with the **kernel binary**: which table word the kernel reads for `WQkv`, the page size it computes
with, its config offsets. A package whose `model.json` and ELF come from different spec versions loads and then reads
wrong addresses (an NPU page fault, or wrong tokens).

So the rules of change are:

- Change the spec: regenerate **both** the ELFs and the package.
- Change the host: keep the sections above as they are, or bump `version`.
- Alignment (4096), the 64-bit low-word-first encoding and the directory entry format are part of the protocol; a change
  needs a new version, not a quiet edit.

## 11. Finding a wrong address

| Symptom | Look at |
|---|---|
| refused at load, field named | section 9 |
| `no contiguous device view of a page` | the allocator of the device (section 7.1) |
| `exceed the token buffer` | `input:input_ids` bytes / 4 of the prefill kernel against the prompt length |
| status word 0 is not `ok` | which SHAVE and its detail word (section 8); `cmx_error` means the kernel was planned with more CMX than it has |
| NPU page fault, DEVICE_LOST after the first launch | the table words (section 6) or the barrier limit (`first_kernel_barrier`) |
| garbage tokens, no error | ELF and `model.json` from different specs (section 10); weight offsets against the index (section 3) |
