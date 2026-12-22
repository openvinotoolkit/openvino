.. {#openvino_docs_ops_internal_DSAPrepare}

DSAPrepare
==========

**Versioned name**: *DSAPrepare*

**Category**: Internal

*DSAPrepare* summarizes complete blocks for sparse attention. For block size
``r = key_block_size > 1``, each raw row contains a key and a gate of width
``D`` each. Append the new rows to the valid partial block. For each complete
block and channel ``c``, compute the following over positions ``s`` in the block.

.. code-block:: python

    weights = softmax(gate[:, c] + pool_bias[c, :])
    summary[c] = sum(weights * key[:, c])

There is no normalization or rotation after pooling.

**Inputs**

1. New raw keys and gates, shape ``[N, L, 2*D]``.
2. Cached summaries, shape ``[N, B_past, D]``.
3. Total valid lengths after appending, integer type i32 or i64, shape
   ``[N]`` or ``[1]``. Each length must be at least ``L``.
4. Cached partial rows, shape ``[N, r-1, 2*D]``.
5. Pool bias, shape ``[D, r]``.

**Outputs**

1. Cached and new summaries, shape ``[N, floor(max(lengths)/r), D]``.
2. Remaining partial rows, shape ``[N, r-1, 2*D]``. For each sequence,
   ``length % r`` rows are valid for the next call.
