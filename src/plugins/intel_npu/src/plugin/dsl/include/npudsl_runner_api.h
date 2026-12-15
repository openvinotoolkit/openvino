/* The runner as a shared library an inference framework loads at run time (npudsl_runner.h through a table).
 *
 * The shared library (CMake target npudsl) exports npudsl_get_runner_api beside npudsl_get_host_api (npudsl_host.h). A host (the NPU plugin of
 * OpenVINO is the first) loads the library (LoadLibrary / dlopen), resolves the symbol and calls the runner through the table: its build
 * needs npudsl_runner.h and this header only, never the DSL build. The table only grows: check `struct_size` covers the members you use,
 * and `version`. It holds the functions of npudsl_runner.h; the stages (npudsl_stages.h) and the sources library are not in it yet.
 *
 * `runner_version` is NPUDSL_RUNNER_API_VERSION of the library: a host that needs a member of npudsl_runner_options (device_ctx: 5, share_model_with: 6) checks it.
 * `flags` says how the library reaches the NPU:
 *   NPUDSL_RUNNER_API_DEVICE_OPS   the library was built against npudsl_device_ops.h: npudsl_runner_options::device_ctx is a pointer to a
 *                                  npudsl_device_ops table (the host's NPU), copied during npudsl_runner_create. Without the flag the
 *                                  library opens the NPU itself and ignores device_ctx.
 */
#ifndef NPUDSL_RUNNER_API_H
#define NPUDSL_RUNNER_API_H

#include "npudsl_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(NPUDSL_EXPORT)
#    if defined(NPUDSL_SHARED_BUILD)
#        if defined(_WIN32)
#            define NPUDSL_EXPORT __declspec(dllexport)
#        else
#            define NPUDSL_EXPORT __attribute__((visibility("default")))
#        endif
#    else
#        define NPUDSL_EXPORT
#    endif
#endif

#define NPUDSL_RUNNER_TABLE_VERSION 1

enum { NPUDSL_RUNNER_API_DEVICE_OPS = 1 };

typedef struct npudsl_runner_api {
    size_t struct_size;
    uint32_t version;           /* NPUDSL_RUNNER_TABLE_VERSION the library was built with */
    uint32_t runner_version;    /* NPUDSL_RUNNER_API_VERSION */
    uint32_t flags;             /* NPUDSL_RUNNER_API_* */

    /* models */
    int (*model_load)(const char *, npudsl_model **, char *, size_t);
    int (*model_parse)(const char *, size_t, npudsl_model **, char *, size_t);
    int (*model_load_files)(const npudsl_files *, npudsl_model **, char *, size_t);
    void (*model_free)(npudsl_model *);
    int (*model_has_package)(const npudsl_model *);
    const char * (*model_origin)(const npudsl_model *);
    int (*model_get_info)(const npudsl_model *, npudsl_model_info *);
    int (*model_weight)(const npudsl_model *, uint32_t, npudsl_weight_info *);
    int64_t (*model_find_weight)(const npudsl_model *, int32_t, const char *);
    int (*device_probe)(char *, size_t, uint32_t *, char *, size_t);

    /* runners and sessions */
    int (*runner_create)(const npudsl_model *, const npudsl_runner_options *, npudsl_runner **, char *, size_t);
    void (*runner_free)(npudsl_runner *);
    const char * (*runner_error)(const npudsl_runner *);
    void * (*runner_weight_data)(npudsl_runner *, uint32_t, uint64_t *);
    int (*runner_load_package)(npudsl_runner *, const char *);
    int (*runner_prepare)(npudsl_runner *);
    int (*runner_eval)(npudsl_runner *, const uint32_t *, size_t, size_t, float *, size_t);
    int (*runner_step)(npudsl_runner *, const uint32_t *, size_t, size_t);
    int (*runner_fill)(npudsl_runner *, const uint32_t *, size_t, size_t);
    int (*runner_logits)(npudsl_runner *, float *, size_t);
    int (*runner_seek)(npudsl_runner *, size_t);
    int (*runner_rewindable)(const npudsl_runner *);
    int (*runner_can_rewind_to)(const npudsl_runner *, size_t);
    uint64_t (*runner_snapshot_bytes)(const npudsl_runner *);
    int (*runner_snapshot)(npudsl_runner *, void *, uint64_t);
    int (*runner_restore)(npudsl_runner *, const void *, uint64_t);
    int (*runner_reset)(npudsl_runner *);
    size_t (*runner_report)(npudsl_runner *, char *, size_t);
    size_t (*runner_position)(const npudsl_runner *);
    int (*runner_poisoned)(const npudsl_runner *);
    uint32_t (*runner_n_ctx)(const npudsl_runner *);
    int (*runner_counts)(const npudsl_runner *, npudsl_counts *);
    int (*runner_last_timing)(const npudsl_runner *, npudsl_timing *);
    int (*runner_last_status)(const npudsl_runner *, npudsl_status_info *);
    int (*runner_setup_stats)(const npudsl_runner *, npudsl_setup_stats *);
    int64_t (*runner_last_token)(const npudsl_runner *);
    uint32_t (*runner_state_count)(const npudsl_runner *);
    int (*runner_state)(const npudsl_runner *, uint32_t, npudsl_state_info *);

    /* (runner_version 7) a package directory or a bundle file by path; see npudsl_host.h */
    int (*model_open)(const char *, const char *, npudsl_model **, char *, size_t);
} npudsl_runner_api;

NPUDSL_EXPORT const npudsl_runner_api * npudsl_get_runner_api(void);
typedef const npudsl_runner_api * (*npudsl_get_runner_api_fn)(void);
#define NPUDSL_GET_RUNNER_API_SYMBOL "npudsl_get_runner_api"

#ifdef __cplusplus
}
#endif

#endif /* NPUDSL_RUNNER_API_H */
