.. {#openvino_docs_ops_internal_DSAPrepare}

DSAPrepare
==========

.. meta::
  :description: Learn about DSAPrepare - an internal operation that pools the index keys of DeepSeek-style sparse attention (DSA) into block keys with a per-channel softmax gate.

**Versioned name**: *DSAPrepare*

**Category**: *Internal*

**Short description**: *DSAPrepare* pools the index keys of new tokens into the keys of complete blocks and keeps the
rows of an incomplete block for the next call.

**Detailed description**:

*DSAPrepare* is the DSA counterpart of *QSAPrepare-17*. It produces the ``block_index_keys`` input of
*SparseAttentionIndexer-17* and has the same functional state interface: the caller passes the previous state in and
receives the updated state. It applies no normalization and no rotation, so the keys must already be normalized.

Every raw row is ``[key | gate]``: ``Di`` key channels, then ``Di`` gate channels. The tokens of a sequence are split into
blocks of ``key_block_size`` consecutive tokens. For channel ``c``, the key of a complete block is

.. math::

    \bar{k}_c = \sum_{s=0}^{r-1} \mathrm{softmax}_s(gate_{s,c} + pool\_bias_{c,s}) \cdot key_{s,c}

where ``r`` is ``key_block_size``, ``s`` is the position of the token in its block, and the softmax is over ``s``.

For sequence ``n``, let ``T = key_length[n]`` be the number of valid tokens after the call and ``L`` the number of new
rows. The call starts at token ``T - L``. If that token is inside a block, the first tokens of the block come from
``past_incomplete_raw_keys``.

.. code-block:: py
   :force:

    def dsa_prepare(raw_index_keys, past_block_index_keys, key_length,
                    past_incomplete_raw_keys, pool_bias, *, key_block_size):
        r = key_block_size
        N, L, width = raw_index_keys.shape
        Di = width // 2
        lengths = np.broadcast_to(key_length, (N,))
        blocks = np.zeros((N, lengths.max() // r, Di), raw_index_keys.dtype)
        incomplete = np.zeros((N, r - 1, width), raw_index_keys.dtype)
        for n in range(N):
            T = lengths[n]
            past = T - L                    # tokens before this call
            cached = past // r              # complete blocks before this call
            blocks[n, :cached] = past_block_index_keys[n, :cached]
            rows = np.concatenate([past_incomplete_raw_keys[n, :past % r], raw_index_keys[n]])
            for b in range(cached, T // r):
                block = rows[(b - cached) * r:(b - cached + 1) * r]
                key, gate = block[:, :Di], block[:, Di:]
                blocks[n, b] = (softmax(gate + pool_bias.T, axis=0) * key).sum(axis=0)
            tail = rows[(T // r - cached) * r:]
            incomplete[n, :len(tail)] = tail
        return blocks, incomplete

**Execution**: *DSAPrepare* is an intermediate form. The TEMPLATE plugin has an ``f32`` reference. *FuseDSAIndexer* fuses it with
*SparseAttentionIndexer* into *QSAIndexer* with ``dsa_kpool`` set to ``true``. Other plugins
cannot execute the operation without this fusion. The fused operation requires the query and ``raw_index_keys`` to have the same length.

**Attributes**

* *key_block_size*

  * **Description**: The number of tokens ``r`` in a block.
  * **Range of values**: an integer greater than ``1``
  * **Type**: ``int``
  * **Required**: *yes*

**Inputs**

* **1**: ``raw_index_keys`` - tensor of type *T* and shape ``[N, L, 2 * Di]``. The ``[key | gate]`` rows of the new tokens.
  **Required.**

* **2**: ``past_block_index_keys`` - tensor of type *T* and shape ``[N, Bp, Di]``. The keys of the cached complete
  blocks. ``Bp`` must be at least ``(key_length[n] - L) // key_block_size`` for every sequence, and can be ``0`` when no
  block is complete. **Required.**

* **3**: ``key_length`` - tensor of type *T_IND* and shape ``[N]`` or ``[1]``. The number of valid tokens after the call,
  at least ``L``: every new row is a token, so padding rows are not supported. A single value applies to every sequence.
  **Required.**

* **4**: ``past_incomplete_raw_keys`` - tensor of type *T* and shape ``[N, key_block_size - 1, 2 * Di]``. The rows of the
  incomplete block, from its first token. Only the first ``(key_length[n] - L) % key_block_size`` rows are read, so the
  initial state can hold any values. **Required.**

* **5**: ``pool_bias`` - tensor of type *T* and shape ``[Di, key_block_size]``. The bias added to the gate for each channel
  and position in the block. **Required.**

**Outputs**

* **1**: ``block_index_keys`` - tensor of type *T* and shape ``[N, max(key_length) // key_block_size, Di]``. The keys of
  the complete blocks. The second dimension depends on the values of ``key_length``. It is dynamic in the model when the
  values are not constant. Blocks after the last complete block of a shorter sequence are not used.

* **2**: ``incomplete_raw_keys`` - tensor of type *T* and shape ``[N, key_block_size - 1, 2 * Di]``. The rows of the
  incomplete block after the call. Rows after the last valid token are not used.

**Types**

* *T*: any supported floating-point type. All inputs of type *T* must have the same type.
* *T_IND*: ``int32`` or ``int64``.

**Example**

.. code-block:: xml
   :force:

   <layer ... type="DSAPrepare" ...>
       <data key_block_size="4"/>
       <input>
           <port id="0"> <!-- `raw_index_keys` -->
               <dim>1</dim>
               <dim>3</dim>
               <dim>256</dim>
           </port>
           <port id="1"> <!-- `past_block_index_keys` -->
               <dim>1</dim>
               <dim>5</dim>
               <dim>128</dim>
           </port>
           <port id="2"> <!-- `key_length`: value [25] -->
               <dim>1</dim>
           </port>
           <port id="3"> <!-- `past_incomplete_raw_keys` -->
               <dim>1</dim>
               <dim>3</dim>
               <dim>256</dim>
           </port>
           <port id="4"> <!-- `pool_bias` -->
               <dim>128</dim>
               <dim>4</dim>
           </port>
       </input>
       <output>
           <port id="5"> <!-- `block_index_keys` -->
               <dim>1</dim>
               <dim>6</dim>
               <dim>128</dim>
           </port>
           <port id="6"> <!-- `incomplete_raw_keys` -->
               <dim>1</dim>
               <dim>3</dim>
               <dim>256</dim>
           </port>
       </output>
   </layer>
