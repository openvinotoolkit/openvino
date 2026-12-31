# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate the DFlash-2 draft fixture with a CPU-only llama.cpp oracle (dflash2_oracle.cpp)."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np

from mmproj_fixtures import finish, save_npz

WIDTH, HEADS, KV_HEADS, HEAD, FFN, VOCAB, LAYERS = 64, 4, 2, 16, 96, 256, 2
BLOCK, KERNEL, GROUP, RANK, TOP_K = 4, 2, 16, 8, 4
TARGET_LAYERS = [2, 3, 4]
MASK, ANCHOR, CONTEXT = 255, 7, 3


def write_model(path):
    rng = np.random.default_rng(20261225)
    w = gguf.GGUFWriter(path, "dflash")
    w.add_block_count(LAYERS)
    w.add_context_length(128)
    w.add_embedding_length(WIDTH)
    w.add_feed_forward_length(FFN)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_key_length(HEAD)
    w.add_value_length(HEAD)
    w.add_bool("dflash.attention.causal", False)
    w.add_rope_freq_base(500000.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_uint32("dflash.block_size", BLOCK)
    w.add_uint32("dflash.conv_kernel_size", KERNEL)
    w.add_uint32("dflash.conv_group_size", GROUP)
    w.add_uint32("dflash.selector_rank", RANK)
    w.add_uint32("dflash.selector_top_k", TOP_K)
    w.add_array("dflash.target_layers", TARGET_LAYERS)
    w.add_uint32("dflash.attention.sliding_window", 2048)
    w.add_array("dflash.attention.sliding_window_pattern", [True] * LAYERS)
    w.add_tokenizer_model("none")
    w.add_vocab_size(VOCAB)
    w.add_uint32("tokenizer.ggml.mask_token_id", MASK)

    def tensor(name, shape, scale=0.05, norm=False):
        value = rng.uniform(0.8, 1.2, shape) if norm else rng.normal(0, scale, shape)
        w.add_tensor(name, value.astype(np.float32))

    projected = 2 * KERNEL * (WIDTH // GROUP)
    tensor("token_embd.weight", (VOCAB, WIDTH), 0.5)
    tensor("output.weight", (VOCAB, WIDTH), 0.2)
    tensor("output_norm.weight", (WIDTH,), norm=True)
    tensor("enc.output_norm.weight", (WIDTH,), norm=True)
    tensor("fc.weight", (WIDTH, len(TARGET_LAYERS) * WIDTH), 0.1)
    tensor("selector_hidden.weight", (RANK, WIDTH), 0.3)
    tensor("selector_predecessor.weight", (VOCAB, RANK), 0.5)
    tensor("selector_successor.weight", (VOCAB, RANK), 0.5)
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        for norm in ("attn_norm", "ffn_norm"):
            tensor(p + norm + ".weight", (WIDTH,), norm=True)
        for kind in ("q", "k"):
            tensor(p + f"attn_{kind}_norm.weight", (HEAD,), norm=True)
        tensor(p + "attn_q.weight", (HEADS * HEAD, WIDTH), 0.15)
        tensor(p + "attn_k.weight", (KV_HEADS * HEAD, WIDTH), 0.15)
        tensor(p + "attn_v.weight", (KV_HEADS * HEAD, WIDTH), 0.15)
        tensor(p + "attn_output.weight", (WIDTH, HEADS * HEAD), 0.1)
        tensor(p + "ffn_gate.weight", (FFN, WIDTH), 0.1)
        tensor(p + "ffn_up.weight", (FFN, WIDTH), 0.1)
        tensor(p + "ffn_down.weight", (WIDTH, FFN), 0.1)
        for side in ("attn", "ffn"):
            tensor(p + f"{side}_conv_base", (2, KERNEL, WIDTH), 0.5)
            tensor(p + f"{side}_conv_proj.weight", (projected, WIDTH), 0.2)
    finish(w)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "test_data/arch_accuracy/dflash2.npz")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        model, reference = Path(directory) / "model.gguf", Path(directory) / "reference.bin"
        features_path = Path(directory) / "features.bin"
        write_model(model)
        features = np.random.default_rng(20261226).uniform(-1, 1, (CONTEXT, len(TARGET_LAYERS) * WIDTH))
        features = features.astype(np.float32)
        features.tofile(features_path)
        subprocess.run([args.oracle, str(model), str(reference), str(features_path), str(CONTEXT), str(ANCHOR)],
                       check=True)
        with reference.open("rb") as f:
            block, vocab, width = np.frombuffer(f.read(12), np.int32)
            logits = np.frombuffer(f.read(int(block * vocab * 4)), np.float32).reshape(block, vocab)
            lattice = np.frombuffer(f.read(int(block * width * 4)), np.float32).reshape(block, width)
            assert not f.read(1)
        save_npz(args.output, {
            "model": np.frombuffer(model.read_bytes(), np.uint8),
            "features": features,
            "logits": logits,
            "lattice": lattice,
            "tokens": np.array([ANCHOR] + [MASK] * (int(block) - 1), np.int64),
            "context": np.array([CONTEXT], np.int64),
        })


if __name__ == "__main__":
    main()
