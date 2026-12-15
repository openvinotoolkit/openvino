/* Generic whole-model DSL runner: C interface.
 *
 * A model is a manifest (model.json, written by the DSL export) plus its kernels linked into the process. The
 * runner knows no model: it binds parameters by role, fills the layer table, launches the decode/prefill kernels and
 * publishes FP32 logits of the last token. Hosts that evaluate tokens (the llama.cpp ggml-npu backend) use only this header;
 * the flows of npudsl_run, which run named stages, add npudsl_stages.h.
 *
 * Lifecycle:
 *   npudsl_model_load      parse + validate the manifest (no device); npudsl_model_load_files for a package whose
 *                          files the host keeps (e.g. sections of a container file it maps)
 *   npudsl_runner_create   open the device, check the target, create the kernels, allocate weight memory
 *   (weights)              npudsl_runner_load_package, npudsl_runner_import (npudsl_sources.h) of every source tensor, or
 *                          writing every npudsl_runner_weight_data region
 *   npudsl_runner_prepare  allocate state/scratch/io, build the layer table and launches
 *   npudsl_runner_eval ... (or npudsl_runner_step + npudsl_runner_logits / npudsl_runner_last_token, and
 *                          npudsl_runner_fill) / npudsl_runner_seek / npudsl_runner_snapshot, _restore / npudsl_runner_reset
 *   npudsl_runner_free
 *
 * Sessions (API 6): one model, several conversations. A runner made with npudsl_runner_options::share_model_with is a session: it uses the
 * device, kernels, weights and scratch of the runner it was given and allocates only its own state (state, KV pages, layer table, io, config,
 * position, pipeline state; with expert offload also its own pools, prefill ring and SSD reader). Create the model runner (create, load the weights), then for each conversation a session (create with
 * share_model_with, prepare) and use it like any runner. The model runner itself needs no prepare and is not meant to evaluate. Sessions of
 * one model may be used from different threads: every call that touches the device is serialized per model (one launch at a time), which is why
 * the scratch (what a kernel needs inside one launch) is one set for all of them; an io buffer is each session's own, since its content outlives the call.
 * npudsl_runner_free of the model runner while sessions live releases it when the last session is freed.
 *
 * Errors: functions returning int return NPUDSL_OK (0) or a negative NPUDSL_E*; the message is available from
 * npudsl_runner_error (or the err buffer of the constructors). A device failure poisons the runner permanently;
 * reset never recovers a poisoned runner. A launch whose completion is unknown (the submit or the wait threw) poisons every runner of that device, the model runner and its
 * sessions and the runners made with share_device_with: it may still be writing the scratch they share. Not thread-safe: one caller at a time per runner (sessions of one model, and runners that share a device,
 * may be called from different threads).
 * Structures with struct_size are versioned by size: set struct_size = sizeof(T) before passing them in.
 */
#ifndef NPUDSL_RUNNER_H
#define NPUDSL_RUNNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NPUDSL_RUNNER_API_VERSION 7   /* 2: the source_* fields of npudsl_model_info are npudsl_sources.h's npudsl_sources_info; 3: package files,
                                         step / fill / logits on demand, rewind checks, snapshots, npudsl_model_info::prefill_tokens;
                                         4: npudsl_model_info::cmx_budget_bytes; 5: npudsl_runner_options::device_ctx;
                                         6: npudsl_runner_options::share_model_with (sessions); 7: npudsl_model_open in the shared library's runner table */

enum {
    NPUDSL_OK = 0,
    NPUDSL_EINVAL = -1,     /* invalid argument; state unchanged */
    NPUDSL_ESTATE = -2,     /* wrong lifecycle step (e.g. eval before prepare) */
    NPUDSL_EDEVICE = -3,    /* device/submission failure; the runner is now poisoned */
    NPUDSL_EPOISONED = -4,  /* an earlier device failure poisoned the runner */
    NPUDSL_EPACKAGE = -5,   /* package files do not match the manifest */
    NPUDSL_ETARGET = -6,    /* the device does not match the manifest target */
    NPUDSL_ENOMEM = -7,
    NPUDSL_ENOTFOUND = -8,  /* the named source tensor is not part of the model */
};

typedef struct npudsl_model npudsl_model;
typedef struct npudsl_runner npudsl_runner;

typedef struct npudsl_model_info {
    size_t struct_size;
    const char * name;          /* manifest strings, valid while the model lives */
    const char * arch;
    const char * device_key;
    uint32_t tiles, shaves_per_tile;
    uint32_t vocab, max_seq, max_tokens, n_layers;
    uint32_t n_weights;         /* weights the host must provide (npudsl_model_weight) */
    uint32_t prefill_kv_only;       /* 1: the prefill kernel only fills the caches; the last prompt token must go through decode (a one-token eval) */
    uint32_t logits_rows;           /* the n_vocab of npudsl_runner_eval: vocab, or the rows of a head that is a subset of it (a reranker's yes / no) */
    uint32_t prefill_tokens;        /* (API 3) the most tokens one prefill launch takes, its token buffer (max_tokens is the kernel's own chunk inside a launch) */
    uint32_t cmx_budget_bytes;      /* (API 4) the tile CMX the kernels were planned with (manifest target.cmx_budget_bytes); 0: the manifest does not say. A host that launches the kernels itself gives each this much CMX */
} npudsl_model_info;

typedef struct npudsl_weight_info {
    size_t struct_size;
    const char * name;
    int32_t layer;              /* -1: global */
    uint64_t bytes;
} npudsl_weight_info;

typedef struct npudsl_state_info {
    size_t struct_size;
    const char * name;
    int32_t layer;
    uint64_t bytes;
    void * data;                /* host-visible; valid after prepare, while the runner lives */
    uint32_t kind;              /* NPUDSL_STATE_*: what a caller that rewinds or snapshots the session must know */
} npudsl_state_info;
enum {
    NPUDSL_STATE_DENSE = 0,       /* rewritten as a whole by every step (a recurrent state): a rewind needs it restored from a copy of the right moment */
    NPUDSL_STATE_POSITIONAL = 1,  /* one entry per position: a rewind is exact, later positions are rewritten */
    NPUDSL_STATE_PAGED = 2,       /* the page directory of a paged KV cache (positional too) */
};

typedef struct npudsl_runner_options {
    size_t struct_size;
    uint32_t n_ctx;             /* logical context limit, 0 = manifest max_seq */
    const npudsl_runner * share_device_with;   /* NULL, or a live runner whose NPU device this one uses too (a draft model beside its target); it must outlive this one */
    uint32_t expert_slots;      /* llm_expert_offload models: the routed experts of every layer live on the SSD, this many in a pool in memory (0: the model is not offloaded) */
    uint32_t les_prefetch;      /* LES (a model whose pipeline.expert_offload has "les"): experts read ahead per hint of the predictor heads; 0 = none (a zeroed struct), NPUDSL_LES_DEFAULT = the model's own number (none for a model without LES) */
    void * device_ctx;          /* (API 5) NULL, or what the NPU runtime backend builds its device from (the OpenVINO backend: a pointer to its launch spec, read during create only); ignored by a backend that needs none. Not used when share_device_with is set */
    npudsl_runner * share_model_with;   /* (API 6) NULL, or the runner whose model this one is a session of (a session, too: its model runner is used): the same manifest, weights loaded (npudsl_runner_load_package, or every source imported).
                                           This runner uses its device, kernels, weights and scratch and allocates only its own state; npudsl_runner_prepare then makes it ready. Excludes share_device_with and device_ctx.
                                           With expert offload it uses the model runner's expert_slots (options->expert_slots must be 0) and has its own pools and SSD reader.
                                           The model runner may be freed before the session (its memory goes with the last session). A session loads no weights: npudsl_runner_load_package, npudsl_runner_import and npudsl_runner_weight_data refuse it */
} npudsl_runner_options;
#define NPUDSL_LES_DEFAULT 0xFFFFFFFFu

typedef struct npudsl_counts {
    size_t struct_size;
    uint64_t prefill, decode, kernels;   /* attempted submissions, cumulative across reset */
} npudsl_counts;

typedef struct npudsl_timing {
    size_t struct_size;
    uint64_t device_us;         /* last eval: submission, wait and status check */
    uint64_t publish_us;        /* last eval: logits copied out of NPU memory, checked and converted (a step reads only the kernel argmax's
                                   logit; npudsl_runner_logits adds the rest when it runs) */
} npudsl_timing;

/* The status area of the last launch: per worker a slot (slot_bytes: status word, detail, CMX figures), then profile_bytes of the kernels' per-site record, then trace_bytes of
   their timeline (0 when the kernels were built without it), the workers one after the other in each part; the layout the per-model runners dumped with --profile / --trace. */
typedef struct npudsl_status_info {
    size_t struct_size;
    const char * kernel;        /* name of the kernel that wrote it */
    const void * area;          /* valid until the next launch */
    uint32_t workers, slot_bytes, profile_bytes, trace_bytes;
} npudsl_status_info;

/* Where setting a runner up went (create .. prepare), for diagnostics. */
typedef struct npudsl_setup_stats {
    size_t struct_size;
    uint64_t create_us;         /* npudsl_runner_create: allocations, the initial zero fill, kernels, fills */
    uint64_t zero_us;           /* zero-filling state, scratch and io memory (in create and prepare) */
    uint64_t import_us;         /* npudsl_runner_import calls, summed */
    uint64_t import_bytes;      /* source bytes they converted */
    uint32_t import_calls;
    uint32_t threads;           /* conversion threads (NPUDSL_IMPORT_THREADS, default: hardware threads) */
    uint64_t prepare_us;
    uint64_t alloc_bytes;       /* NPU-visible memory the runner allocated so far: weights, state, scratch, io */
} npudsl_setup_stats;

/* A model package's files (model.json, npu<key>_<kernel>.elf, blob package files) where the host keeps them.
 * get(ctx, name) sets *data / *bytes to the whole file and returns NPUDSL_OK, or returns NPUDSL_ENOTFOUND; the
 * memory stays valid until release(ctx) (may be NULL), which is called once, when the last model and runner using the
 * files are freed -- also when npudsl_model_load_files fails. Kernel ELFs are copied; blob package files are read
 * during npudsl_runner_load_package only. `label` names the container in messages (copied; may be NULL). */
typedef struct npudsl_files {
    size_t struct_size;
    void * ctx;
    int (*get)(void * ctx, const char * name, const void ** data, uint64_t * bytes);
    void (*release)(void * ctx);
    const char * label;
} npudsl_files;

uint32_t npudsl_runner_api_version(void);

int npudsl_model_load(const char * manifest_path, npudsl_model ** out, char * err, size_t err_size);
int npudsl_model_parse(const char * manifest_text, size_t size, npudsl_model ** out, char * err, size_t err_size);
/* "model.json" of the host's package files; its kernels and blob package are read from the same files. */
int npudsl_model_load_files(const npudsl_files * files, npudsl_model ** out, char * err, size_t err_size);
void npudsl_model_free(npudsl_model * model);
/* 1 if the manifest declares a blob package (npudsl_runner_load_package can fill every weight). */
int npudsl_model_has_package(const npudsl_model * model);
/* Where model.json came from ("" when parsed from text); valid while the model lives. */
const char * npudsl_model_origin(const npudsl_model * model);
int npudsl_model_get_info(const npudsl_model * model, npudsl_model_info * out);
int npudsl_model_weight(const npudsl_model * model, uint32_t index, npudsl_weight_info * out);
/* Index of a weight by (layer, name), or -1. */
int64_t npudsl_model_find_weight(const npudsl_model * model, int32_t layer, const char * name);

/* Probe the NPU without creating a runner: its generation key and tile count. */
int npudsl_device_probe(char * key, size_t key_size, uint32_t * tiles, char * err, size_t err_size);

/* The runner keeps its own copy of the model; the model may be freed afterwards. A session (options->share_model_with) takes the model runner's: `model` may
 * be NULL, or the same manifest (checked: the manifest text must be the same). */
int npudsl_runner_create(const npudsl_model * model, const npudsl_runner_options * options,
                         npudsl_runner ** out, char * err, size_t err_size);
void npudsl_runner_free(npudsl_runner * runner);
const char * npudsl_runner_error(const npudsl_runner * runner);

/* Host-writable, NPU-visible memory of weight `index` (npudsl_model_weight order); NULL on error. */
void * npudsl_runner_weight_data(npudsl_runner * runner, uint32_t index, uint64_t * bytes);
/* Fill every weight from the manifest's blob package in `directory`, or (directory NULL) in the model's own package
 * files (the directory of its model.json, or the host files it was loaded from). */
int npudsl_runner_load_package(npudsl_runner * runner, const char * directory);
/* Fails (NPUDSL_ESTATE) while a source tensor of the sources library (npudsl_sources.h) is still to be imported and no package was loaded. */
int npudsl_runner_prepare(npudsl_runner * runner);

/* Evaluate `n` tokens at `pos` (== npudsl_runner_position); write the last token's `n_vocab` FP32 logits (after the model's
 * logit softcap, if it has one). n == 1 runs the decode kernel, n > 1 the prefill kernel. Argument errors leave all state unchanged. */
int npudsl_runner_eval(npudsl_runner * runner, const uint32_t * tokens, size_t n, size_t pos,
                       float * logits, size_t n_vocab);
/* (API 3) npudsl_runner_eval without publishing: the last token's logits stay in NPU memory until npudsl_runner_logits copies, checks
 * and converts them, or the next evaluation, seek, reset or restore drops them; a greedy host reads npudsl_runner_last_token and no
 * logits. A prefill kernel that only fills the caches runs over the first n - 1 tokens and the decode kernel over the last. NPU memory
 * is slow for the host, so with a kernel argmax (token_out) a step reads only that token's logit (a NaN that reached the hidden state
 * is NPUDSL_EDEVICE here; a lone nonfinite logit elsewhere only at npudsl_runner_logits). */
int npudsl_runner_step(npudsl_runner * runner, const uint32_t * tokens, size_t n, size_t pos);
/* (API 3) Evaluate `n` tokens at `pos` for their state only (a prompt chunk whose logits nobody reads): a prefill kernel that only
 * fills the caches takes all n (no decode launch for the last); afterwards there are no logits and no token. */
int npudsl_runner_fill(npudsl_runner * runner, const uint32_t * tokens, size_t n, size_t pos);
/* (API 3) The last step's (or eval's) `n_vocab` FP32 logits, after the softcap; NPUDSL_ESTATE when there are none. The first call
 * after a step copies them out of NPU memory and checks every value (NPUDSL_EDEVICE, poisoning, if one is not finite). */
int npudsl_runner_logits(npudsl_runner * runner, float * logits, size_t n_vocab);
/* Go back to position `pos` <= npudsl_runner_position: the next eval is at `pos` (prefix reuse of a session). Exact for positional / paged states (later positions are
 * rewritten); a model with NPUDSL_STATE_DENSE states needs them restored by the caller (copies taken with npudsl_runner_state) at the same moment. */
int npudsl_runner_seek(npudsl_runner * runner, size_t pos);
/* (API 3) Whether seek(pos) leaves exactly the state of the first `pos` tokens: always for positional and paged states; for a
 * sliding-window ring (pipeline.kv_ring) while no later position overwrote its window before `pos`; never for any other dense
 * (recurrent) state. rewindable: for every pos. Both 0 before prepare. */
int npudsl_runner_rewindable(const npudsl_runner * runner);
int npudsl_runner_can_rewind_to(const npudsl_runner * runner, size_t pos);
/* (API 3) The state at the current position as an opaque byte string (positional states: only the positions in use; paged caches:
 * the pages in use; what the pipeline keeps of the session, e.g. the LongRoPE mode and the n-gram history), to restore into this
 * runner or another of the same model later (a host switching between conversations). snapshot_bytes is the exact size of the
 * snapshot of the current position (0 before prepare). restore drops the logits; a refused snapshot leaves the state untouched,
 * except one whose pipeline part is corrupt: the session is then reset. */
uint64_t npudsl_runner_snapshot_bytes(const npudsl_runner * runner);
int npudsl_runner_snapshot(npudsl_runner * runner, void * dst, uint64_t bytes);
int npudsl_runner_restore(npudsl_runner * runner, const void * src, uint64_t bytes);   /* position = the snapshot's */
int npudsl_runner_reset(npudsl_runner * runner);   /* all state zero again (positional states: only the positions written since the last reset), position 0; counters kept */
/* Statistics of the pipeline's own work (the expert offload's reads), as text; returns its length, which may exceed `size` (the copy is cut to fit, NUL terminated). 0: none. */
size_t npudsl_runner_report(npudsl_runner * runner, char * out, size_t size);

size_t npudsl_runner_position(const npudsl_runner * runner);
int npudsl_runner_poisoned(const npudsl_runner * runner);
uint32_t npudsl_runner_n_ctx(const npudsl_runner * runner);
int npudsl_runner_counts(const npudsl_runner * runner, npudsl_counts * out);
int npudsl_runner_last_timing(const npudsl_runner * runner, npudsl_timing * out);
int npudsl_runner_last_status(const npudsl_runner * runner, npudsl_status_info * out);   /* NPUDSL_ESTATE before the first launch */
int npudsl_runner_setup_stats(const npudsl_runner * runner, npudsl_setup_stats * out);
/* The kernel's own argmax of the last eval or step (token_out io, before any softcap, which keeps the order), or -1 if that
 * evaluation's kernel has none or it was a fill. */
int64_t npudsl_runner_last_token(const npudsl_runner * runner);
uint32_t npudsl_runner_state_count(const npudsl_runner * runner);
int npudsl_runner_state(const npudsl_runner * runner, uint32_t index, npudsl_state_info * out);

/* Stages (running one named kernel of the manifest, binding memory of the caller's): npudsl_stages.h. */

#ifdef __cplusplus
}
#endif

#endif /* NPUDSL_RUNNER_H */
