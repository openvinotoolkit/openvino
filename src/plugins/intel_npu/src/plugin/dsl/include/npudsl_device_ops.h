/* The device the model runner launches its kernels on, as a table of functions the host fills in (the seam between the runner library and an NPU runtime).
 *
 * The runner is built against ops_shim/npu_runtime.hpp, whose npu::Device / Kernel / Stream sit on this table, so the runner library holds no NPU runtime of its own
 * and needs no OpenVINO. The host passes the table as npudsl_runner_options::device_ctx (a pointer to a npudsl_device_ops, copied during npudsl_runner_create;
 * `user` and what the functions return must stay valid until the runner is freed).
 *
 * A kernel is launched from a ready blob: generic_compute's template blob with the kernel's code patched in (the package's npu<key>_<kernel>.blob, made by
 * npudsl_bundle.py --blobs). The host imports it and runs it as one inference; the runner fills the blob's launch block and the kernel's runtime memory itself, so the
 * host knows nothing of what is inside the blob.
 *
 * Every function that can fail returns 0, or a negative value with a message in err (err_size bytes, always terminated). No function may throw. Threads: the runner
 * calls one function at a time per runner; the table must be callable from the thread that uses the runner.
 * Versioning: a table is versioned by struct_size and `version`; a runner refuses a table older than the functions it calls (and ignores fields it does not know).
 */
#ifndef NPUDSL_DEVICE_OPS_H
#define NPUDSL_DEVICE_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NPUDSL_DEVICE_OPS_VERSION 2

typedef struct npudsl_device_ops {
    size_t struct_size;         /* sizeof(npudsl_device_ops) of the host's build */
    uint32_t version;           /* NPUDSL_DEVICE_OPS_VERSION */
    void * user;                /* handed back as the first argument of every function */

    /* The platform's device id (the manifest's device_key: "5010", "6010") and the tiles every kernel launches on. */
    int (*device_info)(void * user, char * key, size_t key_size, uint32_t * tiles, char * err, size_t err_size);
    int (*healthy)(void * user, char * err, size_t err_size);

    /* Memory the CPU and the NPU both see. device_view returns the address the NPU uses for a pointer inside such an allocation (NULL when it is not one). */
    int (*malloc_shared)(void * user, size_t bytes, void ** out, char * err, size_t err_size);
    void (*free_shared)(void * user, void * p);
    void * (*device_view)(void * user, void * p);

    /* import_blob makes a model of a ready NPU blob (the bytes stay valid until destroy_model). create_launch makes a request on it with its one input and one output,
       both host-visible buffers of the model's ports (`in_bytes`, `out_bytes`), valid until destroy_launch. run_launch runs the request on what is in the input and returns when it
       is finished (the output is then written). */
    int (*import_blob)(void * user, const uint8_t * blob, size_t blob_size, void ** out, char * err, size_t err_size);
    void (*destroy_model)(void * user, void * model);
    int (*create_launch)(void * user, void * model, void ** out, void ** in_buf, size_t * in_bytes, void ** out_buf, size_t * out_bytes, char * err, size_t err_size);
    void (*destroy_launch)(void * user, void * launch);
    int (*run_launch)(void * user, void * launch, char * err, size_t err_size);
} npudsl_device_ops;

#ifdef __cplusplus
}
#endif

#endif
