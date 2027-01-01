# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate crafted .tflite files for the TensorFlow Lite frontend decoder tests.

Each file is a structurally valid FlatBuffer (it passes tflite::VerifyModelBuffer) that exercises
a loader path which previously copied data out of bounds of a present-but-empty constant buffer,
rejected valid non-constant tensors referencing a present-but-empty Buffer[0], or dereferenced a
null optional FlatBuffers vector:

  empty_dense_buffer.tflite
      A dense INT32 constant of shape [1, 4096] whose Buffer.data vector is present but empty; the
      shape requires 16 KiB. Before the fix the loader copied 16 KiB out of the zero-length buffer.
  empty_dense_buffer_large.tflite
      The same with shape [1, 262144] (1 MiB required). Before the fix loading this file crashed
      the process.
  empty_dense_buffer_incomplete_sparsity.tflite
      The same as empty_dense_buffer, with a SparsityParameters table that has no fields. The
      frontend ignores incomplete sparsity metadata and reads the tensor as dense.
  empty_dense_buffer_zero_elements.tflite
      A valid dense INT32 constant of shape [0, 4] (0 bytes required) whose Buffer.data vector is
      present and empty.
  empty_buffer_zero_io.tflite
      A valid graph ADD(ADD(input, weight), weight) -> output where Buffer[0].data is present and
      empty ([]) and is referenced by the graph input, the intermediate tensor and the graph output,
      all of static shape [1, 4]. The weight uses Buffer[1].
  squeeze_without_dims.tflite
      A SQUEEZE op on [1, 3, 1] -> [3] whose SqueezeOptions table is present but whose squeeze_dims
      vector field is absent.
  squeeze_with_explicit_dims.tflite
      A valid SQUEEZE op on [1, 3, 1] -> [3, 1] whose SqueezeOptions table has squeeze_dims = [0].

The files are built with the flatbuffers Python package and the TFLite schema object API shipped
with TensorFlow, so the encoder is upstream code, not a hand-rolled builder.
"""

import os
import struct
import sys

import flatbuffers
from tensorflow.lite.python import schema_py_generated as fb

TT = fb.TensorType
OP = fb.BuiltinOperator


def buffer(data):
    b = fb.BufferT()
    b.data = data  # None -> field absent; [] -> present but empty
    return b


def tensor(name, shape, ttype, buffer_idx):
    t = fb.TensorT()
    t.name = name
    t.shape = list(shape)
    t.type = ttype
    t.buffer = buffer_idx
    return t


def opcode(code):
    c = fb.OperatorCodeT()
    c.deprecatedBuiltinCode = code if code < 127 else 127
    c.builtinCode = code
    c.version = 1
    return c


def finish(subgraph, opcodes, buffers, desc):
    m = fb.ModelT()
    m.version = 3
    m.operatorCodes = opcodes
    m.subgraphs = [subgraph]
    m.buffers = buffers
    m.description = desc
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())


def add_model(shape, const_data, sparsity=None, desc="add"):
    """ADD(input, weight) -> output, all INT32 of the given shape; weight is the constant."""
    sg = fb.SubGraphT()
    sg.name = "main"
    sg.tensors = [tensor("input", shape, TT.INT32, 1), tensor("weight", shape, TT.INT32, 2),
                  tensor("output", shape, TT.INT32, 3)]
    sg.tensors[1].sparsity = sparsity
    sg.inputs = [0]
    sg.outputs = [2]
    op = fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1]
    op.outputs = [2]
    op.builtinOptionsType = fb.BuiltinOptions.AddOptions
    op.builtinOptions = fb.AddOptionsT()
    sg.operators = [op]
    return finish(sg, [opcode(OP.ADD)], [buffer(None), buffer(None), buffer(const_data), buffer(None)], desc)


def empty_buffer_zero_io():
    """Valid graph ADD(ADD(input, weight), weight) -> output with Buffer[0].data = []."""
    shape = [1, 4]
    sg = fb.SubGraphT()
    sg.name = "main"
    sg.tensors = [
        tensor("input", shape, TT.INT32, 0),
        tensor("weight", shape, TT.INT32, 1),
        tensor("mid", shape, TT.INT32, 0),
        tensor("output", shape, TT.INT32, 0),
    ]
    sg.inputs = [0]
    sg.outputs = [3]

    op0 = fb.OperatorT()
    op0.opcodeIndex = 0
    op0.inputs = [0, 1]
    op0.outputs = [2]
    op0.builtinOptionsType = fb.BuiltinOptions.AddOptions
    op0.builtinOptions = fb.AddOptionsT()

    op1 = fb.OperatorT()
    op1.opcodeIndex = 0
    op1.inputs = [2, 1]
    op1.outputs = [3]
    op1.builtinOptionsType = fb.BuiltinOptions.AddOptions
    op1.builtinOptions = fb.AddOptionsT()

    sg.operators = [op0, op1]
    weight_bytes = list(struct.pack("<4i", 10, 20, 30, 40))
    return finish(sg, [opcode(OP.ADD)], [buffer([]), buffer(weight_bytes)], "empty_buffer_zero_io")


def squeeze_model(squeeze_dims, output_shape, desc):
    sg = fb.SubGraphT()
    sg.name = "main"
    sg.tensors = [tensor("input", [1, 3, 1], TT.FLOAT32, 1), tensor("output", output_shape, TT.FLOAT32, 2)]
    sg.inputs = [0]
    sg.outputs = [1]
    op = fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]
    op.outputs = [1]
    so = fb.SqueezeOptionsT()
    so.squeezeDims = squeeze_dims
    op.builtinOptionsType = fb.BuiltinOptions.SqueezeOptions
    op.builtinOptions = so
    sg.operators = [op]
    return finish(sg, [opcode(OP.SQUEEZE)], [buffer(None), buffer(None), buffer(None)], desc)


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <output_dir>", file=sys.stderr)
        sys.exit(1)
    out = os.path.join(sys.argv[1], "decoder_null_and_empty_buffer")
    os.makedirs(out, exist_ok=True)

    files = {
        "empty_dense_buffer.tflite": add_model([1, 4096], [], desc="empty_dense_buffer"),
        "empty_dense_buffer_large.tflite": add_model([1, 262144], [], desc="empty_dense_buffer_large"),
        "empty_dense_buffer_incomplete_sparsity.tflite": add_model([1, 4096], [], sparsity=fb.SparsityParametersT(),
                                                                   desc="empty_dense_buffer_incomplete_sparsity"),
        "empty_dense_buffer_zero_elements.tflite": add_model([0, 4], [], desc="empty_dense_buffer_zero_elements"),
        "empty_buffer_zero_io.tflite": empty_buffer_zero_io(),
        "squeeze_without_dims.tflite": squeeze_model(None, [3], "squeeze_without_dims"),
        "squeeze_with_explicit_dims.tflite": squeeze_model([0], [3, 1], "squeeze_with_explicit_dims"),
    }
    for name, data in files.items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
