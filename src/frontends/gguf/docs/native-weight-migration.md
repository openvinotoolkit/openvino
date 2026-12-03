# GGUF native weights: whole-model conversion plan

Base: `51d49ad1685aad2930ff55a2fb4eed2ac403c674`. Reference only: local branch
`archive/gguf-native-before-redesign-20261202`, checkpoint `137e2a6267`.
Do not merge the archive or use its generated binaries as the baseline.

## 1. Extract without changing the graph

Move the existing file-weight conversion to common transformations. Start with the
whole block decoder module, keeping the file parser, mmap, GenAI reader selection
and architecture translation in the frontend. Separate file I/O from the bounded
block data and logical shape consumed by conversion. Move the legacy grouped
weight construction, row materialization and normalization together with their
policies; keep the frontend as caller until graph parity is demonstrated. Do not
write a second decoder, introduce per-format plugin switches, or promote this
first extraction to the default native path.

Gate: exercise every historical file format against existing independent ggml
fixtures. Compare extracted graph representations and same-device results to the
baseline; run the unfiltered FE suite including teardown. Replay frozen CPU
SDPA and PA logits with identical forced history before changing the caller.

Checkpoint: the block decoder and the `WeightTensors` graph constructor now
live in common transformations. File leaves and static row plans still call the
same constructor; the FE still plans rows and assembles their buffers. The
constructor, grouped dequantization and MXFP4 graph bodies match the base.
The focused suite passed 90/90; the full FE suite passed 805 with 103 skipped
and no failures. Fresh CPU replay matched all 204 frozen rows byte-for-byte
(248320 F32 logits per row, Q4_K and Q5_K diagnostic heads, SDPA and PA,
32/256/1024 prefill tokens). This does not qualify plugin routing or raw IR.

Row-buffer checkpoint: common transformations now create writable row views and
copy aligned column groups across weights, scales and optional zero points.
The FE still selects runs and columns, allocates the result, invokes the decoder
and controls file-page eviction. The raw path retains its existing block layout.
Row/column/concat/tied tests passed 50/50; the full suite passed 805 with 103
skipped. A fresh replay after this extraction matched all 204 frozen CPU rows.

## 2. Define what crosses the frontend boundary

Keep the original immutable bytes and their owner, logical shape, GGUF type and
the conversion role actually used by the legacy file path. Preserve shared
weights and the semantics of row views. Ordinary F32/F16/BF16 stay ordinary.
Represent block payloads in the graph, not in model metadata or FE-private
pointers. Prove type inference and IR round trips for one mixed and one tied
model before extending the representation to all historical formats.

Model rt_info records GGUF origin and the set of quantized file types. Treat the
set as a fast rejection hint, not proof of kernel support. Test model cloning,
GenAI adaptation/submodels and IR save/reload; recognize legacy raw IR without
these hints. Explicit GenAI legacy reading remains a separate contract.

## 3. Move the call to plugin compilation

CPU: apply the complete legacy conversion once, before normal plugin passes.
GPU: inspect all raw uses before mutating anything. Keep the whole model native
only for eligible OCL uses of Q4_K, Q5_K, Q6_K and Q8_0. Check runtime, consumer,
rank, layout and device constraints, not just dtype. Otherwise apply the same
whole-model conversion as CPU. Do not convert plain weights, mix policies per
tensor, or mutate the caller's model. Remove the public switch only after parity.

Gate: a supported-only model takes native OCL; one unsupported format or one
unsupported use of a supported format forces complete conversion. Check no raw
blocks survive fallback, and check actual GPU stages on the native case.
Verify CPU and non-OCL GPU without relying on skipped device tests.

## 4. Prune and qualify

Remove extra native OCL formats and GGUF-specific CM kernels/registrations in
separate changes after routing is correct. Use the archive for the four-format
dispatch, upload-shuffle IDs, Q4 fallback tests and actual kernel observations;
do not remove a compatible file format or unrelated CM kernels.

Compare fallback to the old file frontend (not the old native kernel): Q4_1
affine rounding, Q5_K head vs ordinary matrix, Q8_1 F32 multiplication, Q8_K
F32 scales, affine zero-scale/nonzero-offset, packed ternary Gather and shared
zero points, negative indices and expert weight port only. Do not infer the
supplied-reader policy from a file weight name. Run the existing 9B frozen
matrix (2 heads x 2 backends x 3 lengths x 17 full-vocabulary rows), check all
204 rows bytewise and retain fresh artifacts outside the frozen data. Record
runtime identity, real devices, skipped tests and unsupported cases separately.