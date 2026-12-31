.. {#openvino_docs_ops_internal_PagedQSAIndexer}

PagedQSAIndexer
===============

.. meta::
  :description: Learn about PagedQSAIndexer - a paged, model-specific plan producer for Qwen Sparse Attention (QSA) under continuous batching / PagedAttention page tables. It consumes per-token RoPE cos/sin, maintains full-history raw-K, incremental summary and block-start RoPE caches over the main page table and emits selections containing only complete blocks.

**Versioned name**: *PagedQSAIndexer*

**Category**: *Internal*

**Short description**:
The *PagedQSAIndexer* is the **model-specific plan producer** for Qwen Sparse Attention (QSA) in its
**paged** form, used under **continuous batching / PagedAttention page tables**. It consumes externally projected
indexer queries and keys, applies query RMSNorm/RoPE, appends raw keys, generates summaries for completed blocks,
and produces block selections. *PagedQSAIndexer* owns its recurrent caches **in place** as explicitly-passed
paged tensors and reads the shared main PagedAttention page table (``block_indices`` / ``block_indices_begins``).
It performs the *K-side compression chain* (pooled key mean-pool, RMSNorm, RoPE with the caller-supplied cos/sin of each completed
block's first logical token), maintains the full-history ``index_key_cache``, ``index_block_rope_cache`` and
incremental ``block_index_keys_cache``, and emits a clean ``(selected_block_indices, selected_block_count)``
block-selection contract for the paired *SparseAttention* consumer, which derives the causal tail itself. It **supports page-aligned prefix caching** (see "Prefix Caching" below): because
``page_size % key_block_size == 0``, cached physical pages already have their ``block_index_keys_cache`` populated, so a
matched prompt prefix skips summary recomputation for the cached pages.

**Data flow and cache organization**

The K-side history is maintained as three in-place paged caches. The raw-K, summary and rope caches use the
main PagedAttention page table and are passed as explicit inputs.

``page_size`` (tokens per physical page) is **not an attribute**: as in *PagedAttentionExtension*, it is derived
from the cache shapes, ``page_size = index_key_cache.shape[2]``. It must equal the block size of the main
PagedAttention ``key_cache`` / ``value_cache`` and satisfy ``block_index_keys_cache.shape[2] * key_block_size == page_size``.

- ``block_index_keys_cache`` ``[num_blocks, H_ik, page_size / key_block_size, D_idx]``: the mean-pooled, RMSNorm'ed,
  first-token-RoPE'ed summary key of each *completed* block. This is the incrementally-updated artifact that
  makes the per-token update :math:`O(1)`. It is addressed by the **same page table** as the main PagedAttention
  KV cache (``block_indices`` / ``block_indices_begins``). For sequence ``s``, block ``b`` (covering logical
  tokens ``[b*r, (b+1)*r - 1]``) is stored at the physical location
  ``block_index_keys_cache[phys, :, slot_in_page, :]`` with
  ``phys = block_indices[block_indices_begins[s] + (b * r) // page_size]`` and
  ``slot_in_page = (b * r % page_size) // r``. The second dimension is the **configurable index-key head count
  ``H_ik``** (never hard-coded to ``1``). This requires
  ``page_size % key_block_size == 0`` so every summary slot maps to a fixed position inside one physical page.

- ``index_key_cache`` ``[num_blocks, H_ik, page_size, D_idx]``: all projected, unnormalized, unrotated
  indexer keys stored at their logical token positions. For sequence ``s`` and logical token ``pos``, the operation writes
  ``index_key_cache[phys, :, pos % page_size, :]`` where
  ``phys = block_indices[block_indices_begins[s] + pos // page_size]``. The second dimension is the configurable
  index-key head count ``H_ik``. This is full-history storage, not a per-sequence ring: it removes ring wraparound,
  capacity sizing, and cross-block slot-alias hazards, at the cost of memory proportional to the full sequence.
- ``index_block_rope_cache`` ``[num_blocks, page_size / key_block_size, 2 * indexer_rotary_dim]``: the RoPE
  coefficients of each QSA block's first logical token, stored as one row that interleaves its ``rope_cos`` and
  ``rope_sin`` rows, ``(cos_0, sin_0, cos_1, sin_1, ...)``, and addressed through the same page table and at the
  same per-page granularity as
  ``block_index_keys_cache``. Written
  once, when that first token is processed (which may be an earlier invocation than the one that completes the
  block), and read back once when the block completes to rotate its summary. Only one row per block is kept, not
  one per raw key.
- ``rope_cos`` / ``rope_sin`` ``[tokens, indexer_rotary_dim]``: per-token rotate-half RoPE coefficients of the
  current tokens in the Hugging Face layout (``cat(freqs, freqs)``, both halves equal), row ``t`` aligned with
  ``index_query`` row ``t``. They are the same per-token
  cos/sin consumed by the main attention RoPE, so the indexer shares its RoPE coordinates (including any mRoPE or
  other multi-axis position scheme, resolved by the producer) and needs neither ``position_ids`` nor a
  position-indexed rotary table. A query is rotated with its own row; the row of a block's first token is copied
  into ``index_block_rope_cache`` for that block's summary.

A block is *completed* once exactly :math:`r` raw keys have been appended. The flush reads the block's contiguous
raw-key slice from the shared paged cache and writes its pooled, normalized, first-token-rotated summary
into ``block_index_keys_cache``. The last, partially-filled block is not summarized and is never included in this
operation's selection. *SparseAttention* independently derives and processes the causal tail for each query from its
logical position.

**Prefix Caching**

Because ``page_size % key_block_size == 0``, a cached physical page always has every ``block_index_keys_cache`` slot for
its completed blocks already populated — the summary layout is page-aligned. Prefix caching is **page-aligned**:
the scheduler only matches prefixes whose length is a whole multiple of ``page_size``.

.. note::
   **Why page-aligned matching is required.** Since ``page_size % key_block_size == 0``, any page-aligned
   ``matched_len`` (a multiple of ``page_size``) also satisfies ``matched_len % key_block_size == 0``, so the new
   sequence starts at a complete-block boundary. Its shared physical pages contain raw-K history, summaries and
   block-start RoPE rows, and are only **read**; the suffix writes into **new** pages, so no copy-on-write is
   needed. Prefix matching remains page-aligned because the page table shares whole physical pages, not partial
   pages. If the matched prefix is not a whole multiple of ``page_size``, it must be **rounded down** to the page
   boundary (``matched_len := matched_len - matched_len % page_size``); otherwise the suffix would need to write
   into a shared physical page.

**Execution flow.** When a new request's prompt shares a page-aligned prefix with a previously-cached one, the
scheduler:

1. Detects the shared prefix length, **rounds it down** to a multiple of ``page_size``, and advances ``past_lens``
   by that length (``past_lens[B] = matched_len``). The shared KV pages — and therefore their ``block_index_keys_cache``
   rows — are reused by the page table; ``block_indices[B]`` points at the shared pages first, then at new pages
   for the suffix.
2. The op processes only the *unmatched suffix* (logical positions ``>= past_lens[B]``), writing raw keys and
   newly completed summaries into the **new** suffix pages. No COW, no overwrite of the shared prefix pages.
3. The op **skips recomputing summaries for the cached prefix pages**: it only scores against the existing summary
   keys of the shared prefix blocks (reading them directly) plus the newly-written suffix summaries. The matching
   raw-K pages are retained as full history and are likewise read-only for the shared prefix.

This is *lossless* with respect to the sparse plan **given deterministic summary computation**: the summary keys
for the prefix blocks are byte-identical to what a fresh prefill would have produced, so the emitted
``(selected_block_indices, selected_block_count)`` for the suffix is exactly what it would be had the prefix been re-computed. The cost
of prefix caching is therefore only the *scoring* over the (already-summarized) prefix blocks, not the
*construction* of those summaries.

**Worked example.** Let ``page_size = 16`` and ``key_block_size = 4``. Request A writes 40 tokens:
page ``P0 = [0..15]`` (blocks 0–3), page ``P1 = [16..31]`` (blocks 4–7), page ``P2 = [32..39]`` (blocks 8–9, the
last page partially filled). Request B shares the first 35 tokens of A. Whole pages shared: ``32 = floor(35 / 16) *
16``, so ``past_lens[B] = 32`` and ``block_indices[B] = [P0, P1, Pnew]``. B's suffix is tokens ``32..`` in ``Pnew``;
it processes logical positions ``32, 33, ...`` (fresh raw-K writes to the suffix pages). At logical position ``pos = 40``
(block ``10``), B scores blocks ``0..7`` from shared pages ``P0/P1`` and blocks ``8, 9`` from its own ``Pnew``
(just flushed).

**Why page-aligned rounding is mandatory.** If one attempted to share ``34`` tokens, the page table could not
represent that prefix as whole shared pages: the page containing tokens ``32, 33`` would also contain positions
that B must write independently. Sharing that page would alias the two sequences' writable raw-K/summary storage;
copying or allocating a private page is required. Therefore the prefix length is rounded down to the page boundary.

**Full-prompt hit.** When the whole prompt is cached, the scheduler must still run at least one prompt token to
produce logits. It MUST back off by a **whole page**, not by one token: with ``matched_len`` already rounded down,
if ``matched_len == prompt_len`` then ``matched_len := prompt_len - page_size`` and the last prompt page is not
shared; B gets a private page for it and recomputes its ``page_size`` tokens (raw K, block-start RoPE rows and
summaries). Setting ``past_lens[B] = prompt_len - 1`` instead is invalid: the replayed token would write raw K
(and, when it completes a block, a summary) into a shared physical page. If ``prompt_len`` is not a multiple of
``page_size``, the rounding above already leaves a non-empty suffix and no extra back-off is needed. In the
worked example, a request B whose 32-token prompt equals A's first 32 tokens gets ``past_lens[B] = 16`` and
``block_indices[B] = [P0, Pnew]``, and recomputes tokens ``16..31``.

.. note::
    **Rollback (e.g. speculative decoding).** There is no ``ring_capacity`` and no raw-K ring window, so rollback
    depth is not limited by the op, only by the pages the scheduler still retains. To roll sequence ``s`` back to
    logical length ``L``, the scheduler sets ``past_lens[s] = L`` and replays from position ``L``. The op keeps no
    separate valid-length state: the visible summaries of every query are derived from its logical position
    (``n_complete = floor((pos + 1) / r)``), so summaries of blocks beyond ``L`` are hidden automatically and are
    overwritten when the replay completes those blocks again. The replay overwrites raw K at the same logical
    positions, rewrites ``index_block_rope_cache`` for every replayed block start, and recomputes the summary of every
    block it completes. A block that started before ``L`` (``L % r != 0``) reuses its retained first ``L % r`` raw
    keys and its retained RoPE row. Rolling back into a page shared through prefix caching is not allowed, because
    the replay would write into that shared page; the scheduler must first give the sequence a private copy of the
    page (the same copy-on-write it applies to the main KV cache).

**Logical positions and RoPE coordinates**

The op separates the *logical KV index* used for block addressing and causal filtering from the *RoPE
coefficients* used for positional rotation. The **logical position** of a token is derived from ``past_lens`` and
the sequence partition (``subsequence_begins``): for sequence ``s`` and token ``t``,
:math:`pos = past\_lens[s] + (t - subsequence\_begins[s])`. This logical position drives (a) which blocks are
causally valid and (b) the raw-K, summary and rope-cache page/offset. It is never used as a RoPE angle: query
``t`` is rotated with ``(rope_cos[t], rope_sin[t])``, and the summary of block ``b`` is rotated with the
coefficients of the token at logical position ``b * r`` (the block's first token), read from
``index_block_rope_cache`` rather than recomputed from ``b * r``. ``index_block_rope_cache`` is written once, in
whichever invocation first appends the block's first token, so by the time the block completes (possibly several
invocations later) the coefficients are already resident. When one invocation both starts and completes a block,
an implementation may use that invocation's own ``rope_cos``/``rope_sin`` row instead of reading back the
just-written cache row; the result is identical.

**Position schemes.** The op never sees position ids or rotary frequencies, so any scheme the producer applies to
the per-token cos/sin (mRoPE sections, non-monotonic or gapped positions, scaled RoPE variants) is reproduced
exactly, without an op change. Block membership (which ``r`` raw keys form one block) still follows the plain
logical-token count; only the coefficients applied to the pooled result come from the block's first token.

**Score computation**

For a query at logical position :math:`p` with normalized and rotated query
:math:`q_h = \mathrm{RoPE}_{\rho(p)}(\mathrm{RMSNorm}(q^{idx}_h)) \in \mathbb{R}^{D_{idx}}` (per index-query
head :math:`h`, stored as *T_ACT*) and block :math:`b` whose per-index-key-head summary key is
:math:`\bar{k}_{b,\mathrm{kv}(h)} \in \mathbb{R}^{D_{idx}}`, the per-selection-head score is a **grouped reduction
over index-query heads**:

.. math::

    H_{iq} \bmod H_{ik} = 0, \quad G = H_{iq} / H_{ik}, \quad \mathrm{kv}(h) = \lfloor h / G \rfloor, \quad
    \mathrm{sel}(h) = \lfloor \mathrm{kv}(h) \cdot H_{sel} / H_{ik} \rfloor

    s_{b, sh} = \mathrm{scale} \cdot \sum_{\substack{h \in [0, H_{iq}) \\ \mathrm{sel}(h) = sh}}
        \mathrm{ReLU}\!\left( \langle q_{h},\, \bar{k}_{b,\mathrm{kv}(h)} \rangle \right)

where :math:`\bar{k}_{b,\mathrm{kv}(h)} =
\mathrm{RoPE}_{\rho(b\cdot r)}(\mathrm{RMSNorm}(\tfrac{1}{r}\sum_{j=0}^{r-1} k_{b\cdot r + j,\mathrm{kv}(h)}))`
is the per-index-key-head block summary key and :math:`\rho(p)` is the ``(rope_cos, rope_sin)`` row of the token at
logical position :math:`p`, as recorded in ``index_block_rope_cache``. Queries use :math:`\rho` of their own token.
The rotation is the split-half (rotate-half) RoPE of Hugging Face Transformers over the first
:math:`R = \mathrm{indexer\_rotary\_dim}` channels, computed in ``fp32``; the channels after :math:`R` are not
rotated:

.. math::

    x' = x \odot \cos + \mathrm{rotate\_half}(x) \odot \sin, \quad
    \mathrm{rotate\_half}(x) = (-x_{R/2}, \ldots, -x_{R-1}, x_0, \ldots, x_{R/2-1})

with ``cos`` and ``sin`` the ``R``-wide ``rope_cos``/``rope_sin`` row. In Hugging Face RoPE both halves of a row are
equal, so this is :math:`x'_j = x_j \cos_j - x_{j + R/2} \sin_j`,
:math:`x'_{j + R/2} = x_{j + R/2} \cos_j + x_j \sin_j` for :math:`0 \le j < R/2`.

The ReLU is applied *per index-query head before reduction over
heads*, matching the QSA scoring semantics. Under QSA (:math:`H_{iq} = 4`, :math:`H_{ik} = 1`,
:math:`H_{sel} = 1`) all four index-query heads map to the single selection head.

**DSA k-pool mode**

With ``dsa_kpool`` set to ``true``, the operation runs the indexer of DeepSeek-style sparse attention (DSA) with pooled
keys. The page table, prefix caching, causal filtering and top-k selection do not change. The differences are:

- **Raw keys**: a row of ``raw_index_keys`` holds ``[key | gate]`` for each index-key head, ``2 * D_idx`` channels.
  ``index_key_cache`` stores the same rows, so its last dimension is ``2 * D_idx``. The caller normalizes the keys.
- **Block key**: a per-channel softmax gate replaces the mean, RMSNorm and RoPE. For channel :math:`c` of block :math:`b`:

  .. math::

      \bar{k}_{b,c} = \sum_{j=0}^{r-1} \mathrm{softmax}_j(gate_{b \cdot r + j,\, c} + pool\_ape_{c,j}) \cdot key_{b \cdot r + j,\, c}

  ``block_index_keys_cache`` keeps its last dimension ``D_idx``.
- **Query**: used as given, without RMSNorm and RoPE.
- **Score**: every index-query head has its own weight for each token :math:`t`, and ``scale`` is not used:

  .. math::

      s_{b, sh} = \sum_{\substack{h \in [0, H_{iq}) \\ \mathrm{sel}(h) = sh}}
          head\_weights_{t,h} \cdot \mathrm{ReLU}\!\left( \langle q_{h},\, \bar{k}_{b,\mathrm{kv}(h)} \rangle \right)

The mode needs inputs 13 and 14, and ``indexer_rotary_dim = 0``, ``query_norm = false`` and ``query_rope = false``. The rope
inputs and ``index_block_rope_cache`` then have a last dimension of zero, and the norm weights are not used. The
pseudo-code below shows the default mode.

**Selection heads vs. index-key heads**

- ``H_ik`` (index-key heads): the heads of the indexer *key* projection, taken from the ``raw_index_keys`` shape. Each
  produces an independent per-block summary key.
- ``H_iq`` (index-query heads): the heads of the indexer *query* projection, taken from the ``index_query`` shape, with
  ``H_iq % H_ik == 0``.
- ``num_selection_heads`` (:math:`H_{sel}`): the heads of the emitted *selection*, in ``{1, H_ik}``. Under QSA,
  :math:`H_{sel} = 1` — a single shared selection drives every query/KV head of the main attention.

The grouping is fully determined by ``H_iq % H_ik == 0`` and ``H_sel`` (see the formula above); there is no
additional partition constraint.

The RMSNorm used for the pooled block key is defined as

.. math::

    \mathrm{rms\_norm}(x, w, \mathrm{epsilon}) = x \cdot \mathrm{rsqrt}\!\left( \mathrm{mean}(x^2) + \mathrm{epsilon} \right) \cdot w

computed in ``fp32`` regardless of the input precision. Qwen's Gemma-style scale :math:`(1 + w)` is folded by the
model converter into the stored weight :math:`w' = 1 + w`, so the op consumes the already-shifted weight.

**Numerics of the block summary.** The pooled key is accumulated in ``fp32`` and rounded to *T_CACHE* before RMSNorm,
matching the reference model (``mean(k.float()).to(k.dtype)``); RMSNorm and RoPE are then evaluated in ``fp32``
and the result is stored to ``block_index_keys_cache`` as *T_CACHE*. An implementation MAY keep the pooled mean in ``fp32``
instead of rounding it to *T_CACHE*; the summaries then differ by at most one rounding of *T_CACHE*, which can change the
selection only among blocks whose scores are equal within that error.

**Numerics of the query.** ``index_query`` is RMSNorm'ed and rotated in ``fp32`` and the result is rounded once to *T_ACT*
(``f16`` on GPU) before scoring. The dot products, ReLU, head reduction and ``scale`` are evaluated in ``fp32``
on the *T_ACT* query and *T_CACHE* summary values. The reference model rounds the query to *T_ACT* after RMSNorm and again
after RoPE; an implementation MAY do so, which differs by at most one rounding of *T_ACT*.

**Score scale.** ``scale`` multiplies every score of a query by the same positive constant, so it never changes
the ranking: in exact arithmetic ``selected_block_indices`` and ``selected_block_count`` do not depend on its value. It is kept for
parity with the reference scoring (``1 / sqrt(indexer_head_dim)``); an implementation MAY omit the
multiplication.

**Selection, tie-breaking, and top-k**

- A block is *causally valid* for a query at logical position :math:`p` iff its last token is at most :math:`p`,
  i.e. :math:`N_{complete}(p) = \lfloor (p + 1) / r \rfloor`. Only these causally-valid complete blocks participate
  in the top-k.
- The number of selected *complete* blocks per selection head is capped at ``block_topk``; the output width is
  ``K_max = block_topk``. ``selected_block_count`` counts complete-block IDs only and is exactly
  ``min(block_topk, n_complete)``; no tail ID or tail token indices are emitted.
- **Tie-breaking and ordering**: among equal scores the *smaller block index* (earlier block) wins; the op
  computes the selection as ``argsort(-scores, kind='stable')``, takes the first ``k`` entries, and emits them in
  **strictly ascending** block order (``sort(order[:k])``), yielding a deterministic, implementation-independent,
  monotone result. The valid output prefix ``selected_block_indices[t, sh, :selected_block_count[t, sh]]`` is sorted ascending.
- **Causal tail**: it is not part of the selection output. *SparseAttention* derives
  ``tail_start = floor((p+1)/r) * r`` for each query and attends token positions ``tail_start..p`` inclusive;
  this span is empty at a complete-block boundary.

**Pseudo-code (numpy)**

.. code-block:: py
    :force:

    import numpy as np

    def relu(x):
        return np.maximum(x, 0)

    def rms_norm(x, w, epsilon):
        # fp32 over the last axis; w is the already-shifted (1 + w) weight
        x = x.astype(np.float32)
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon) * w.astype(np.float32)

    def apply_partial_rope(x, cos, sin, rotary_dim):
        # Hugging Face rotate-half over the first rotary_dim channels, in fp32; cos/sin: [..., rotary_dim]
        half = rotary_dim // 2
        x = x.astype(np.float32)
        r = x[..., :rotary_dim].copy()
        rotated = np.concatenate([-r[..., half:], r[..., :half]], axis=-1)
        x[..., :rotary_dim] = r * cos + rotated * sin
        return x

    def seq_of_token(t, subsequence_begins):
        # the unique s with subsequence_begins[s] <= t < subsequence_begins[s + 1]
        return int(np.searchsorted(subsequence_begins, t, side='right')) - 1

    def paged_qsa_indexer(index_query, raw_index_keys, rope_cos, rope_sin,
                          q_norm_weight, k_norm_weight,
                          past_lens, subsequence_begins,
                          block_indices, block_indices_begins,
                          index_key_cache, index_block_rope_cache, block_index_keys_cache,
                          *, key_block_size, block_topk, num_selection_heads,
                          indexer_rotary_dim, indexer_head_dim,
                          epsilon, scale):
        # index_query:            [tokens, H_iq * D_idx]   (raw external projection; norm/RoPE applied here)
        # raw_index_keys:            [tokens, H_ik * D_idx]   (raw external projection)
        # rope_cos, rope_sin: [tokens, indexer_rotary_dim]  (per-token rotate-half coefficients)
        # q_norm_weight, k_norm_weight: [D_idx]
        # past_lens:        [num_sequences]  (logical length of each sequence before this step)
        # subsequence_begins:   [num_sequences + 1]  split pointers into the token stream (len == tokens)
        # block_indices:    [total_logical_blocks]   logical -> physical block map (shared with main PA)
        # block_indices_begins: [num_sequences + 1]  split pointers into block_indices (len == total_logical_blocks)
        # index_key_cache: [num_blocks, H_ik, page_size, D_idx] (full history, shared page table)
        # index_block_rope_cache: [num_blocks, page_size // r, 2 * indexer_rotary_dim], interleaved (cos_j, sin_j)
        # block_index_keys_cache:    [num_blocks, H_ik, page_size // r, D_idx]
        # returns: selected_block_indices [tokens, H_sel, K_max]  (int32; -1 = pad), K_max = block_topk
        #          selected_block_count   [tokens, H_sel]         (int32)
        tokens = index_query.shape[0]
        num_sequences = past_lens.shape[0]
        Hiq = index_query.shape[1] // indexer_head_dim      # index-query heads, derived from the shape
        Hik = raw_index_keys.shape[1] // indexer_head_dim      # index-key heads, derived from the shape
        Hsel = num_selection_heads
        r = key_block_size
        page_size = index_key_cache.shape[2]      # derived from the cache, not an attribute
        Dr = indexer_rotary_dim
        Kmax = block_topk
        G = Hiq // Hik                                # index-query heads per index-key head
        spp = page_size // r                          # block slots per physical page
        assert page_size % r == 0 and Hiq % Hik == 0 and Hsel in (1, Hik)

        k = np.reshape(raw_index_keys, (tokens, Hik, indexer_head_dim))
        q = np.reshape(index_query, (tokens, Hiq, indexer_head_dim))
        q = rms_norm(q, q_norm_weight, epsilon)
        q = apply_partial_rope(q, rope_cos[:, None, :], rope_sin[:, None, :], indexer_rotary_dim)
        q = q.astype(index_query.dtype)                     # rounded once to T_ACT before scoring
        # 1. Per-token K-side update, addressed by logical page and offset. Full-history raw K
        #    means no ring wraparound or ring-capacity constraint.
        for s in range(num_sequences):
            base = past_lens[s]                       # logical position of the first token of this chunk
            for t in range(subsequence_begins[s], subsequence_begins[s + 1]):
                pos = base + (t - subsequence_begins[s])    # global logical position
                # page_size % r == 0, so a block's raw keys, summary and rope row share one physical page.
                phys = block_indices[block_indices_begins[s] + pos // page_size]
                slot = (pos // r) % spp
                index_key_cache[phys, :, pos % page_size, :] = k[t].astype(index_key_cache.dtype)  # [Hik, Di]
                if pos % r == 0:
                    # First token of block `pos // r`: record its RoPE coefficients once.
                    index_block_rope_cache[phys, slot, 0::2] = rope_cos[t].astype(index_block_rope_cache.dtype)
                    index_block_rope_cache[phys, slot, 1::2] = rope_sin[t].astype(index_block_rope_cache.dtype)
                if pos % r == r - 1:
                    # Block `pos // r` is now complete: read its page-local raw-K slice, mean-pool (fp32),
                    # RMSNorm, then rotate with its first token's recorded coefficients.
                    raw_start = (pos - (r - 1)) % page_size
                    pooled = np.mean(index_key_cache[phys, :, raw_start:raw_start + r, :]
                                     .astype(np.float32), axis=1).astype(block_index_keys_cache.dtype)  # [Hik, Di]
                    nb = rms_norm(pooled, k_norm_weight, epsilon)                     # [Hik, Di]
                    row = index_block_rope_cache[phys, slot, :]
                    bar = apply_partial_rope(nb, row[0::2], row[1::2], Dr)
                    block_index_keys_cache[phys, :, slot, :] = bar.astype(block_index_keys_cache.dtype)  # [Hik, Di]

        # 2. Score the causally-valid complete blocks per selection head (grouped per-query-head reduction).
        scores = {}
        for t in range(tokens):
            s = seq_of_token(t, subsequence_begins)
            pos = past_lens[s] + (t - subsequence_begins[s])
            n_complete = (pos + 1) // r
            for sh in range(Hsel):
                for b in range(n_complete):
                    phys = block_indices[block_indices_begins[s] + (b * r) // page_size]
                    slot_in_page = (b * r % page_size) // r
                    score = 0.0
                    for kv in range(Hik):
                        if (kv * Hsel) // Hik != sh:
                            continue
                        bar = block_index_keys_cache[phys, kv, slot_in_page, :].astype(np.float32)  # [Di]
                        q_h = q[t, kv * G:(kv + 1) * G, :].astype(np.float32)              # [G, Di]
                        # ReLU per index-query head on the dot product, then sum over heads (reference: relu(q·k).sum(heads))
                        score += np.sum(relu(np.sum(q_h * bar[None, :], axis=-1)))
                    scores[(t, sh, b)] = score * scale

        # 3. Top-k over causally-valid complete blocks per selection head; stable tie-break, ascending order.
        selected_block_indices = np.full((tokens, Hsel, Kmax), -1, dtype=np.int32)
        selected_block_count   = np.zeros((tokens, Hsel), dtype=np.int32)
        for t in range(tokens):
            s = seq_of_token(t, subsequence_begins)
            pos = past_lens[s] + (t - subsequence_begins[s])
            n_complete = (pos + 1) // r
            for sh in range(Hsel):
                n_sel = min(block_topk, n_complete)
                scores_arr = np.array([scores[(t, sh, b)] for b in range(n_complete)], dtype=np.float32)
                order = np.argsort(-scores_arr, kind='stable')
                picked = np.sort(order[:n_sel])          # strictly ascending block indices
                selected_block_indices[t, sh, :n_sel] = picked
                selected_block_count[t, sh] = n_sel
        return selected_block_indices, selected_block_count


**Attributes**

* *key_block_size*

  * **Description**: :math:`r`, the number of raw token keys pooled into one block key (``4`` for Qwen QSA).
  * **Type**: ``int``
  * **Required**: *yes*
  * **Constraints**: ``key_block_size >= 1``. The derived ``page_size`` must be a multiple of ``key_block_size``
    (this is what makes Prefix Caching page-aligned and lossless).

* *block_topk*

  * **Description**: Maximum number of *complete* blocks selected per selection head and the output width
    ``K_max``. The causal tail is not part of this output and does not consume a selection slot. For Qwen QSA it is
    ``indexer_budget / key_block_size``.
  * **Type**: ``int``
  * **Required**: *yes*
  * **Constraints**: ``block_topk >= 1``.

* *num_selection_heads*

  * **Description**: Number of selection heads :math:`H_{sel}` in the emitted contract. Must be ``1`` or
    ``H_ik`` (the index-key head count taken from ``raw_index_keys``). Each index-query head :math:`h` is mapped to a
    selection head via :math:`\mathrm{sel}(h) = \lfloor \mathrm{kv}(h) \cdot H_{sel} / H_{ik} \rfloor`, where
    :math:`\mathrm{kv}(h) = \lfloor h / G \rfloor` and :math:`G = H_{iq} / H_{ik}`.
  * **Type**: ``int``
  * **Default value**: ``1``
  * **Required**: *no*
  * **Constraints**: ``num_selection_heads == 1`` (QSA default) or ``num_selection_heads == H_ik``.

* *indexer_rotary_dim*

  * **Description**: RoPE dimension used by the indexer (partial rotary). Only the first
    ``indexer_rotary_dim`` channels of each query head and block summary are rotated; the trailing
    ``indexer_head_dim - indexer_rotary_dim`` channels are passed through unrotated. ``rope_cos`` / ``rope_sin``
    carry ``indexer_rotary_dim`` coefficients per token; an ``index_block_rope_cache`` row carries
    ``2 * indexer_rotary_dim`` interleaved values ``(cos_0, sin_0, cos_1, sin_1, ...)``. Because ``rope_cos`` / ``rope_sin`` are shared with the main
    attention RoPE, this equals the main attention rotary dimension.
  * **Type**: ``int``
  * **Required**: *yes*
  * **Constraints**: even, ``0 <= indexer_rotary_dim <= indexer_head_dim``.

* *indexer_head_dim*

  * **Description**: Head dimension :math:`D_{idx}` of the indexer.
  * **Type**: ``int``
  * **Required**: *yes*
  * **Constraints**: ``indexer_head_dim >= 1``.

* *epsilon*

  * **Description**: Epsilon for both RMSNorms (query and pooled block key).
  * **Type**: ``float``
  * **Default value**: ``1e-6``
  * **Required**: *no*
  * **Constraints**: ``epsilon > 0``.

* *scale*

  * **Description**: Positive multiplier applied to every block score (see "Score scale"). It does not affect
    the selection outputs. When omitted, the default is resolved at op construction, so a serialized IR always
    carries the actual value.
  * **Type**: ``float``
  * **Default value**: ``1.0 / sqrt(indexer_head_dim)``
  * **Required**: *no*
  * **Constraints**: ``scale > 0``.

* *query_norm*

  * **Description**: Whether query RMSNorm has been absorbed into the indexer. ``false`` is an intermediate
    graph-fusion state in which query normalization remains outside the operation.
  * **Type**: ``boolean``
  * **Default value**: ``true``
  * **Required**: *no*
  * **Constraints**: Must be ``true`` for execution, or ``false`` with ``dsa_kpool``.

* *query_rope*

  * **Description**: Whether query RoPE has been absorbed into the indexer. ``false`` is an intermediate
    graph-fusion state in which query rotation remains outside the operation.
  * **Type**: ``boolean``
  * **Default value**: ``true``
  * **Required**: *no*
  * **Constraints**: Must be ``true`` for execution, or ``false`` with ``dsa_kpool``.

* *dsa_kpool*

  * **Description**: Selects the DSA k-pool mode (see "DSA k-pool mode").
  * **Type**: ``boolean``
  * **Default value**: ``false``
  * **Required**: *no*
  * **Constraints**: ``true`` needs ``query_norm = false``, ``query_rope = false`` and ``indexer_rotary_dim = 0``.


**Inputs**

* **0**: ``index_query``
  A 2D tensor of type *T_ACT* with shape ``[tokens, H_iq * D_idx]``.
  Raw projected indexer queries before indexer RMSNorm and RoPE. The operation applies both internally. **Required.**

* **1**: ``raw_index_keys``
  A 2D tensor of type *T_ACT* with shape ``[tokens, H_ik * D_idx]``.
  Current-step projected indexer keys. The index-key head count ``H_ik`` is derived from this shape and may be
  greater than one. Keys are written to the full-history
  raw-K cache at the logical token position. With ``dsa_kpool``, the shape is ``[tokens, H_ik * 2 * D_idx]``.
  **Required.**

* **2**: ``rope_cos``
  A 2D tensor of type *T_ACT* with shape ``[tokens, indexer_rotary_dim]``. ``rope_cos[t, :]`` is the rotate-half RoPE
  cosine of token ``t`` for the first ``indexer_rotary_dim`` channels, in the Hugging Face layout
  (``cat(freqs, freqs)``, both halves equal).
  Intended to be the same per-token cosine tensor consumed by the main attention RoPE; the operation does not
  recompute angles, so producers should evaluate them in ``fp32`` before any cast to *T_ACT*. **Required.**

* **3**: ``rope_sin``
  A 2D tensor of type *T_ACT* with shape ``[tokens, indexer_rotary_dim]``; the sine counterpart of ``rope_cos``
  with the same layout. **Required.**

* **4**: ``q_norm_weight``
  A 1D tensor of type *T_ACT* with shape ``[D_idx]``. RMSNorm weight for raw projected indexer queries. **Required.**

* **5**: ``k_norm_weight``
  A 1D tensor of type *T_ACT* with shape ``[D_idx]``.
  RMSNorm weight for pooled block keys. **Required.**

* **6**: ``past_lens``
  A 1D tensor of type *T_IND* with shape ``[num_sequences]``.
  Logical KV length of each sequence before this step. When Prefix Caching matches a prompt prefix, this is
  advanced by the matched prefix length, so the op skips the cached prefix pages. The global logical position of a
  token is ``past_lens[s] + (t - subsequence_begins[s])``. **Required.**

* **7**: ``subsequence_begins``
  A 1D tensor of type *T_IND* with shape ``[num_sequences + 1]``.
  Splits the token stream among sequences: sequence ``s`` uses tokens
  ``[subsequence_begins[s] : subsequence_begins[s + 1]]``. **Required.**

* **8**: ``block_indices``
  A 1D tensor of type *T_IND* with shape ``[total_logical_blocks]``.
  The main PagedAttention logical-to-physical block map; also addresses ``index_key_cache``,
  ``block_index_keys_cache`` and ``index_block_rope_cache``. **Required.**

* **9**: ``block_indices_begins``
  A 1D tensor of type *T_IND* with shape ``[num_sequences + 1]``.
  Splits ``block_indices`` among sequences: sequence ``s`` owns blocks
  ``block_indices[block_indices_begins[s] : block_indices_begins[s+1]]``. **Required.**

* **10**: ``index_key_cache``
  A 4D tensor of type *T_CACHE* with shape ``[num_blocks, H_ik, page_size, D_idx]``; ``page_size`` is read from
  ``shape[2]``. Full-history cache of projected, unnormalized, unrotated keys, addressed through the same ``block_indices`` /
  ``block_indices_begins`` page table as the main KV cache. For logical position ``pos``, the operation writes to physical
  page ``block_indices[block_indices_begins[s] + pos // page_size]`` and offset ``pos % page_size``. The ``H_ik``
  head count is configurable, never hard-coded to ``1``. With ``dsa_kpool``, the last dimension is ``2 * D_idx``.
  Updated in place. **Required.**

* **11**: ``index_block_rope_cache``
  A 3D tensor of type *T_CACHE* with shape ``[num_blocks, page_size // key_block_size, 2 * indexer_rotary_dim]``.
  One row per QSA block holding the RoPE coefficients of that block's first logical token, interleaved as
  ``(cos_0, sin_0, cos_1, sin_1, ...)``, i.e. ``row[2j] = rope_cos[t, j]`` and ``row[2j + 1] = rope_sin[t, j]``
  for ``0 <= j < indexer_rotary_dim``.
  Addressed through the same page table as ``block_index_keys_cache``: physical page
  ``block_indices[block_indices_begins[s] + pos // page_size]``, slot
  ``(pos // key_block_size) % (page_size // key_block_size)``. Written once, in whichever invocation appends the
  token with ``pos % key_block_size == 0``, and read back once the block completes to rotate that block's summary.
  Updated in place. **Required.**

* **12**: ``block_index_keys_cache``
  A 4D tensor of type *T_CACHE* with shape ``[num_blocks, H_ik, page_size // key_block_size, D_idx]``.
  Mean-pooled + RMSNorm'ed + first-token-RoPE'ed summary keys of each completed block, addressed through the
  shared main PA page table (``block_indices`` / ``block_indices_begins``). The ``H_ik`` head count is
  configurable, never hard-coded to ``1``. Updated in place. **Required.**

* **13**: ``pool_ape``
  A 2D tensor of type *T_ACT* with shape ``[D_idx, key_block_size]``.
  The bias added to the gate for each channel and position in the block. **Required with** ``dsa_kpool``, **absent
  otherwise.**

* **14**: ``head_weights``
  A 2D tensor of type *T_ACT* with shape ``[tokens, H_iq]``.
  The weight of each index-query head in the block score. **Required with** ``dsa_kpool``, **absent otherwise.**

Inputs 10, 11 and 12 are mutated in place. When they are model inputs, the bound tensors MUST be device-visible
storage of the exact port element type (e.g. a GPU RemoteTensor or USM host tensor); a runtime that would stage
them through a host copy or precision conversion MUST reject the binding instead of silently dropping the update.
A scheduler that copies, swaps or forks physical pages of the main KV cache (copy-on-write, beam search) MUST
apply the same page operation to inputs 10, 11 and 12.


**Outputs**

* **0**: ``selected_block_indices``
  A 3D tensor of type *T_IND* with shape ``[tokens, H_sel, K_max]``, where ``K_max = block_topk``.
  Contains only selected complete-block IDs. For query ``t`` and selection head ``sh``, the valid prefix
  ``selected_block_indices[t, sh, :selected_block_count[t, sh]]`` is **strictly ascending and duplicate-free**; ``-1`` is padded only
  after the prefix (no interior holes). *SparseAttention* derives the causal tail per query; it is not represented
  in this output. **Required.**

* **1**: ``selected_block_count``
  A 2D tensor of type *T_IND* with shape ``[tokens, H_sel]``.
  Number of selected complete-block IDs per selection head per query, equal to
  ``min(block_topk, n_complete)``. Tail tokens are not counted. **Required.**

For the QSA configuration ``H_sel = 1``, the logical selection ABI is ``selected_block_indices[T, K]`` and
``selected_block_count[T]``, with ``T = tokens`` and ``K = block_topk``. The explicit ``H_sel`` axis above is retained for
the generalized multi-selection-head form.


**Shape inference and type rules**

* ``T_ACT`` is a floating-point type (``float32``, ``float16``, ``bfloat16``) shared by inputs 0-5, 13 and 14.
* ``T_CACHE`` is a floating-point type (``float32``, ``float16``, ``bfloat16``) shared by inputs 10-12.
  ``T_ACT`` and ``T_CACHE`` may differ; implementations that require equal types must reject that combination explicitly.
* ``T_IND`` is ``int32`` (the page-table inputs and both outputs).
* ``tokens``, ``num_sequences`` and ``subsequence_begins`` must be consistent:
  ``subsequence_begins[0] == 0`` and ``subsequence_begins[-1] == tokens``.
* ``block_indices_begins[0] == 0`` and ``block_indices_begins[-1] == len(block_indices)`` (block splits).
* ``index_query`` last dimension equals ``H_iq * indexer_head_dim``; ``raw_index_keys`` last dimension equals
  ``H_ik * indexer_head_dim``, with both head counts derived from the shapes and ``H_iq % H_ik == 0`` and
  ``H_sel`` in ``{1, H_ik}``.
* ``page_size`` is derived as ``index_key_cache.shape[2]`` and must satisfy ``page_size % key_block_size == 0``
  and equal the main KV cache block size; ``block_index_keys_cache`` dim 2 equals ``page_size // key_block_size``, dim 1
  equals ``H_ik``, and dim 0 equals ``num_blocks`` (shared with the main KV ``key_cache`` dim 0).
* ``index_key_cache`` dim 0 equals ``num_blocks`` (shared with main KV cache), dim 1 equals ``H_ik``, and dim 2
  equals ``page_size``; it stores raw K for the full logical history, with no ring-capacity attribute.
* ``rope_cos`` and ``rope_sin`` both have shape ``[tokens, indexer_rotary_dim]``, with dim 0 equal to the
  ``index_query`` dim 0.
* ``index_block_rope_cache`` dim 0 equals ``num_blocks`` (shared with the main KV cache and ``index_key_cache``),
  dim 1 equals ``page_size // key_block_size`` (shared with ``block_index_keys_cache``) and dim 2 equals
  ``2 * indexer_rotary_dim``; it must be writable and stores one row per completed-or-pending block, not a per-token
  or ring-capacity tensor.
* ``selected_block_indices`` last dimension ``K_max`` equals ``block_topk``; ``selected_block_count[t, sh] == min(block_topk, n_complete)``
  per query, hence ``<= K_max``. The valid
  prefix ``selected_block_indices[t, sh, :selected_block_count[t, sh]]`` is **strictly ascending** and contains no ``-1`` entries.
* ``selected_block_count == 0`` only when ``n_complete == 0`` (``pos < key_block_size - 1``). A causal *SparseAttention*
  consumer still attends the automatically-derived tail ``0..pos`` in that case, so its result is nonzero.

**Types**

* *T_ACT*: ``float32``, ``float16`` or ``bfloat16``.
* *T_CACHE*: ``float32``, ``float16`` or ``bfloat16``.
* *T_IND*: ``int32``.


**Example**

The example below shows a single query token at logical position ``9`` (``past_lens[0] = 9``, one token in the
step) with ``key_block_size = 4``, ``block_topk = 2`` (so ``K_max = block_topk = 2``), ``num_selection_heads = 1``,
``H_iq = 4``, ``H_ik = 1``, and ``page_size = 16`` (taken from ``index_key_cache.shape[2]``). The history written before this step covers
blocks ``{0:[0..3], 1:[4..7]}`` (complete) and block ``2:[8]`` (incomplete). Causally-valid complete blocks for
``pos = 9`` are ``{0, 1}``. After a stable top-2 by score, the selection head emits ``selected_block_indices = [[[0, 1]]]``
and ``selected_block_count = [[2]]`` in strictly ascending order. *SparseAttention* independently derives the tail positions
``[8, 9]`` for this query; the tail is absent from the selection output/count. With ``H_iq = 4`` and ``H_ik = 1``,
all four index-query heads participate in the single selection head's score.

.. code-block:: xml
   :force:

   <layer ... type="PagedQSAIndexer">
       <data key_block_size="4" block_topk="2" num_selection_heads="1" indexer_head_dim="128"
             indexer_rotary_dim="64" epsilon="1e-6"
             scale="0.088388"/>
       <input>
           <port id="0">   <!-- index_query: [tokens, H_iq*D_idx] -->
               <dim>1</dim><dim>512</dim>
           </port>
           <port id="1">   <!-- raw_index_keys: [tokens, H_ik*D_idx] -->
               <dim>1</dim><dim>128</dim>
           </port>
           <port id="2">   <!-- rope_cos: [tokens, rotary_dim] -->
               <dim>1</dim><dim>64</dim>
           </port>
           <port id="3">   <!-- rope_sin: [tokens, rotary_dim] -->
               <dim>1</dim><dim>64</dim>
           </port>
           <port id="4">   <!-- q_norm_weight: [D_idx] -->
               <dim>128</dim>
           </port>
           <port id="5">   <!-- k_norm_weight: [D_idx] -->
               <dim>128</dim>
           </port>
           <port id="6">   <!-- past_lens: [num_sequences] -->
               <dim>1</dim>
           </port>
           <port id="7">   <!-- subsequence_begins: [num_sequences+1] -->
               <dim>2</dim>
           </port>
           <port id="8">   <!-- block_indices: [total_logical_blocks] -->
               <dim>1</dim>
           </port>
           <port id="9">   <!-- block_indices_begins: [num_sequences+1] -->
               <dim>2</dim>
           </port>
           <port id="10">  <!-- index_key_cache: [num_blocks, H_ik, page_size, D_idx] -->
               <dim>1</dim><dim>1</dim><dim>16</dim><dim>128</dim>
           </port>
           <port id="11">  <!-- index_block_rope_cache: [num_blocks, page_size//r, 2*rotary_dim], writable -->
               <dim>1</dim><dim>4</dim><dim>128</dim>
           </port>
           <port id="12">  <!-- block_index_keys_cache: [num_blocks, H_ik, page_size//r, D_idx] -->
               <dim>1</dim><dim>1</dim><dim>4</dim><dim>128</dim>
           </port>
       </input>
       <output>
           <port id="13" precision="I32">  <!-- selected_block_indices: [tokens, H_sel, K_max=block_topk] -->
               <dim>1</dim><dim>1</dim><dim>2</dim>
           </port>
           <port id="14" precision="I32">  <!-- selected_block_count: [tokens, H_sel] -->
               <dim>1</dim><dim>1</dim>
           </port>
       </output>
   </layer>