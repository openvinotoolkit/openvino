LinearAttention
===============


.. meta::
  :description: Learn about LinearAttention-17 - recurrent linear attention for prefill and autoregressive decoding.

**Versioned name**: *LinearAttention-17*

**Category**: *Sequence processing*

**Short description**: *LinearAttention* runs the recurrence of linear attention models (GLA, RetNet, DeltaNet,
Gated DeltaNet) over a sequence, carrying a ``[dk, dv]`` state per value head. It covers
`ONNX LinearAttention <https://onnx.ai/onnx/operators/onnx__LinearAttention.html>`__ and the
``com.microsoft.LinearAttention`` contrib operator.

**Detailed description**:

Every value head ``h`` keeps a state ``S`` of shape ``[dk, dv]``, initialized from ``past_state`` or with zeros.
Tokens are processed in order ``t = 0, ..., T - 1``; ``k``, ``v``, ``q`` are the token vectors of the heads mapped
to ``h`` (see **Head mapping**):

.. code-block:: py
    :force:

    def LinearAttention(query, key, value, past_state=None, decay=None, beta=None, *, update_rule, scale):
        S = past_state if past_state is not None else zeros([B, Hv, dk, dv])  # computed in f32
        for t in range(T):
            if update_rule in ("gated", "gated_delta"):
                S = exp(decay[:, t]) * S                       # broadcast over dv
            u = v[t]
            if update_rule in ("delta", "gated_delta"):
                u = beta[:, t] * (v[t] - Transpose(S) @ k[t])  # [dv]
            S = S + Outer(k[t], u)
            states[:, t] = S
            output[:, t] = scale * Transpose(S) @ q[t]         # [dv]
        present_state = S

The recurrence and the readout are computed in ``f32``: inputs are converted once and the state is not rounded
between tokens. ``output`` is converted to the type of ``query``; ``present_state`` and ``states`` to the type of
``past_state`` (the type of ``query`` when ``past_state`` is absent).

**Head mapping**: the head counts are taken from the input shapes. ``Hv`` must be a multiple of ``Hk``, and ``Hq``
and ``Hv`` must divide one another. Value head ``h`` uses key head ``floor(h * Hk / Hv)``.

* ``Hq >= Hv``: query head ``i`` reads value head ``floor(i * Hv / Hq)`` and writes output head ``i``.
* ``Hq < Hv``: value head ``h`` is read by query head ``floor(h * Hq / Hv)`` and writes output head ``h``.

The output has ``max(Hq, Hv)`` heads; adjacent heads share a state or a query.

**Attributes**

* *update_rule*

  * **Description**: state update rule.
  * **Range of values**: ``linear`` (``S + k (x) v``), ``gated`` (``exp(g) S + k (x) v``), ``delta``
    (``S + k (x) beta (v - S^T k)``), ``gated_delta`` (``exp(g) S + k (x) beta (v - (exp(g) S)^T k)``)
  * **Type**: ``string``
  * **Default value**: ``gated_delta``
  * **Required**: *no*

* *scale*

  * **Description**: readout scale; ``0`` selects ``1 / sqrt(dk)``. Must be finite.
  * **Range of values**: a finite floating-point number
  * **Type**: ``float``
  * **Default value**: ``0``
  * **Required**: *no*

**Inputs**

An absent optional input followed by a present one is passed as a ``Constant`` of shape ``[0]``; trailing absent
inputs may be omitted. An empty tensor of any other shape (e.g. ``[B, 0, Hv]`` for an empty sequence) is a present
input.

* **1**: ``query`` - tensor of type *T* and shape ``[B, T, Hq, dk]``. **Required.**
* **2**: ``key`` - tensor of type *T* and shape ``[B, T, Hk, dk]``. **Required.**
* **3**: ``value`` - tensor of type *T* and shape ``[B, T, Hv, dv]``. **Required.**
* **4**: ``past_state`` - tensor of type *T_STATE* and shape ``[B, Hv, dk, dv]``, the initial state. **Optional**;
  zeros of type *T* when absent.
* **5**: ``decay`` - log-space decay, tensor of type *T* and shape ``[B, T, Hv]`` (per head) or ``[B, T, Hv, dk]``
  (per key element). **Required** for ``gated`` and ``gated_delta``, absent otherwise.
* **6**: ``beta`` - update rate, tensor of type *T* and shape ``[B, T, Hv]`` (per head) or ``[B, T, 1]`` (shared).
  **Required** for ``delta`` and ``gated_delta``, absent otherwise.

**Outputs**

* **1**: ``output`` - tensor of type *T* and shape ``[B, T, max(Hq, Hv), dv]``.
* **2**: ``present_state`` - tensor of type *T_STATE* and shape ``[B, Hv, dk, dv]``, the state after the last token.
  For ``T = 0`` it equals the initial state.
* **3**: ``states`` - tensor of type *T_STATE* and shape ``[B, T, Hv, dk, dv]``; ``states[:, t]`` is the state
  after token ``t``. For ``T > 0`` the last entry equals ``present_state``; for ``T = 0`` it is empty.
  Implementations do not need to compute it when it has no consumers.

**Types**

* *T*: ``f32``, ``f16`` or ``bf16``.
* *T_STATE*: ``f32``, ``f16`` or ``bf16``, independent of *T*.

**Dimensions**

* ``B`` - batch size; ``T`` - sequence length, may be ``0``.
* ``Hq``, ``Hk``, ``Hv`` - query, key and value heads, positive.
* ``dk``, ``dv`` - key and value head sizes, positive.

**Examples**

*Example 1: Gated DeltaNet layer, 16 query and key heads, 32 value heads*

.. code-block:: xml
    :force:

    <layer id="6" name="la" type="LinearAttention" version="opset17">
        <data update_rule="gated_delta" scale="0"/>
        <input>
            <port id="0" precision="FP32"> <!-- query -->
                <dim>-1</dim> <dim>-1</dim> <dim>16</dim> <dim>128</dim>
            </port>
            <port id="1" precision="FP32"> <!-- key -->
                <dim>-1</dim> <dim>-1</dim> <dim>16</dim> <dim>128</dim>
            </port>
            <port id="2" precision="FP32"> <!-- value -->
                <dim>-1</dim> <dim>-1</dim> <dim>32</dim> <dim>128</dim>
            </port>
            <port id="3" precision="FP32"> <!-- past_state -->
                <dim>-1</dim> <dim>32</dim> <dim>128</dim> <dim>128</dim>
            </port>
            <port id="4" precision="FP32"> <!-- decay -->
                <dim>-1</dim> <dim>-1</dim> <dim>32</dim>
            </port>
            <port id="5" precision="FP32"> <!-- beta -->
                <dim>-1</dim> <dim>-1</dim> <dim>32</dim>
            </port>
        </input>
        <output>
            <port id="6" precision="FP32"> <!-- output -->
                <dim>-1</dim> <dim>-1</dim> <dim>32</dim> <dim>128</dim>
            </port>
            <port id="7" precision="FP32"> <!-- present_state -->
                <dim>-1</dim> <dim>32</dim> <dim>128</dim> <dim>128</dim>
            </port>
            <port id="8" precision="FP32"> <!-- states -->
                <dim>-1</dim> <dim>-1</dim> <dim>32</dim> <dim>128</dim> <dim>128</dim>
            </port>
        </output>
    </layer>
