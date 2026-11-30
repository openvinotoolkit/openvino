# LES Lookahead Prefetch

Lookahead Expert Streaming (LES) overlaps prediction of the next MoE layer's routed experts with demand-driven loading of expert weights from disk into bounded device-resident slots. The active implementation is built around `LookaheadRegistry`, `LookaheadContext`, `ExpertPrefetcher`, and the OTD `LRUCache`.

## Enablement

Set `GPU_MOE_LOOKAHEAD_PREFETCH` to `true` and configure an offload ratio from 1 through 99. LES currently requires the OpenCL runtime, one inference stream, and record/replay disabled. The network must contain a supported MoE/router link; unsupported links continue without lookahead. The feature is disabled by default and is not acquired when offload is disabled.

## Runtime Flow

`LookaheadRegistry` shares a weakly registered context by network ID. The context builds eligible layer links, manages predictor state, and binds each offloaded provider to an `ExpertPrefetcher`. When an upstream layer produces a prediction for the next eligible layer, the prefetcher schedules expert loads on independent in-order copy streams. Each worker owns staging buffers; upload events and slot last-use events order copies against prediction, compute, and reuse.

At demand time, the LRU cache partitions routed experts into ready, in-flight, and missing sets. Compute waits only on the events for slots it consumes. Missing experts are loaded asynchronously, while speculative work that is stale or no longer useful can be cancelled. A failed transfer signals dependent events with an error; the lookahead context cancels outstanding work, waits for workers to quiesce, resets bound caches, and allows a later execution to retry.

## Runtime Controls

These environment variables are implementation/debug controls, not additional configuration properties:

- `MOE_LES_WORKERS`: copy worker count; defaults to `4`, accepts `1`, `4`, or `8`.
- `MOE_LES_PIPELINE_UPLOADS=1`: allows workers to pipeline up to two pending uploads.
- `MOE_LES_MULTITOKEN_WAVES`: defaults to `1`; enables capacity-bounded waves for multi-token demand.
- `MOE_LES_TRACE=1` and `MOE_LES_WAVE_TRACE=1`: emit transfer and wave traces.
- `OV_GPU_LES_PREDICT_COMPARE=1`: collect prediction-recall comparison data.
- `MOE_OTD_PERF_LOG=1` and `OV_GPU_LES_CACHE_METRICS=1`: emit OTD and cache performance metrics.

`MOE_LES_TIME_VERIFIER_DRAIN` enables verifier-drain timing when set. These controls are intended for diagnostics and experiments; the supported user-facing enablement is the GPU lookahead property together with offload configuration.