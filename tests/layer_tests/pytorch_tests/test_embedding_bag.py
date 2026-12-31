# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import platform

import pytest

from pytorch_layer_test_class import PytorchLayerTest


class TestEmbeddingBag1dOffsets(PytorchLayerTest):
    def _prepare_input(self, indicies_dtype, per_sample_weights=False):
        import numpy as np

        indices = np.array([2, 2, 2, 2, 4, 3, 2, 9]).astype(indicies_dtype)
        weights = self.random.randn(10, 10)
        offsets = np.array([0, 4, 4]).astype(indicies_dtype)
        if per_sample_weights:
            per_sample_weights = self.random.randn(*indices.shape)
            return (indices, weights, offsets, per_sample_weights)
        return (indices, weights, offsets)

    def create_model(self, mode, per_sample_weights):
        import torch
        import torch.nn.functional as F

        class aten_embedding_bag(torch.nn.Module):
            def __init__(self, mode=None, per_sample_weights=False) -> None:
                super().__init__()
                self.mode = mode
                if per_sample_weights:
                    self.forward = self.forward_offsets_per_sample_weights

            def forward(self, indicies, weight, offsets):
                return F.embedding_bag(indicies, weight, offsets, mode=self.mode)

            def forward_offsets_per_sample_weights(
                self, indicies, weight, offsets, per_sample_wights
            ):
                return F.embedding_bag(
                    indicies,
                    weight,
                    offsets,
                    mode=self.mode,
                    per_sample_weights=per_sample_wights,
                )


        return (
            aten_embedding_bag(mode, per_sample_weights),
            "aten::embedding_bag",
        )

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    # TracerWarning comes from inside torch.nn.functional.embedding_bag (size check on
    # per_sample_weights) which is not actionable at the test level.
    @pytest.mark.filterwarnings("ignore:Converting a tensor to a Python boolean:torch.jit.TracerWarning")
    @pytest.mark.parametrize("indicies_dtype", ["int", "int32"])
    @pytest.mark.parametrize(
        "mode, per_sample_weights", [("mean", False), ("sum", False), ("sum", True)]
    )
    @pytest.mark.xfail(
        condition=platform.system() == "Darwin" and platform.machine() == "arm64",
        reason="Ticket - 122715",
    )
    def test_embedding_bag(
        self, ie_device, precision, ir_version, indicies_dtype, mode, per_sample_weights
    ):
        self._test(
            *self.create_model(mode, per_sample_weights),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={
                "indicies_dtype": indicies_dtype,
                "per_sample_weights": per_sample_weights,
            },
            trace_model=True,
            dynamic_shapes=not per_sample_weights and ie_device != "GPU"
        )


class TestEmbeddingBag2d(PytorchLayerTest):
    def _prepare_input(self, indicies_size, indicies_dtype, per_sample_weights):
        import numpy as np

        indices = self.random.randint(0, 9, size=indicies_size, dtype=indicies_dtype)
        weights = self.random.randn(10, 10)
        if per_sample_weights:
            per_sample_weights = self.random.randn(*indices.shape)
            return (indices, weights, per_sample_weights)
        return (indices, weights)

    def create_model(self, mode, per_sample_weights):
        import torch
        import torch.nn.functional as F

        class aten_embedding_bag(torch.nn.Module):
            def __init__(self, mode=None, per_sample_weights=False) -> None:
                super().__init__()
                self.mode = mode
                if per_sample_weights:
                    self.forward = self.forward_per_sample_weights

            def forward(self, indicies, weight):
                return F.embedding_bag(indicies, weight, mode=self.mode)

            def forward_per_sample_weights(self, indicies, weight, per_sample_wights):
                return F.embedding_bag(
                    indicies,
                    weight,
                    mode=self.mode,
                    per_sample_weights=per_sample_wights,
                )


        return (
            aten_embedding_bag(mode, per_sample_weights),
            "aten::embedding_bag",
        )

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    @pytest.mark.parametrize("indicies_size", [[1, 1], [2, 5], [3, 10], [4, 7]])
    @pytest.mark.parametrize("indicies_dtype", ["int", "int32"])
    @pytest.mark.parametrize(
        "mode, per_sample_weights", [("mean", False), ("sum", False), ("sum", True)]
    )
    @pytest.mark.xfail(
        condition=platform.system() == "Darwin" and platform.machine() == "arm64",
        reason="Ticket - 122715",
    )
    # TracerWarning comes from inside torch.nn.functional.embedding_bag (size check on
    # per_sample_weights) which is not actionable at the test level.
    @pytest.mark.filterwarnings("ignore:Converting a tensor to a Python boolean:torch.jit.TracerWarning")
    def test_embedding_bag(
        self,
        ie_device,
        precision,
        ir_version,
        indicies_dtype,
        indicies_size,
        mode,
        per_sample_weights,
    ):
        self._test(
            *self.create_model(mode, per_sample_weights),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={
                "indicies_size": indicies_size,
                "indicies_dtype": indicies_dtype,
                "per_sample_weights": per_sample_weights,
            },
            trace_model=True,
            dynamic_shapes=not per_sample_weights and ie_device != "GPU"
        )


class TestEmbeddingBagPretrained(PytorchLayerTest):
    def _prepare_input(self, indicies_size, indicies_dtype, per_sample_weights):
        import numpy as np

        indices = self.random.randint(0, 9, size=indicies_size, dtype=indicies_dtype)
        if per_sample_weights:
            per_sample_weights = self.random.randn(*indices.shape)
            return (indices, per_sample_weights)
        return (indices,)

    def create_model(self, mode, per_sample_weights):
        import torch
        import numpy as np

        # Generate weights outside the inner class to use test's seeded random
        embedding_weights = torch.from_numpy(self.random.randn(10, 10))

        class aten_embedding_bag(torch.nn.Module):
            def __init__(self, mode=None, per_sample_weights=False) -> None:
                super().__init__()
                self.mode = mode

                self.embeddings = torch.nn.EmbeddingBag.from_pretrained(
                    embedding_weights, mode=mode
                )
                if per_sample_weights:
                    self.forward = self.forward_per_sample_weights

            def forward(self, indicies):
                return self.embeddings(indicies)

            def forward_per_sample_weights(self, indicies, per_sample_wights):
                return (
                    self.embeddings(indicies, per_sample_weights=per_sample_wights),
                )


        return (
            aten_embedding_bag(mode, per_sample_weights),
            "aten::embedding_bag",
        )

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.precommit_fx_backend
    @pytest.mark.parametrize("indicies_size", [[1, 1], [2, 5], [3, 10], [4, 7]])
    @pytest.mark.parametrize("indicies_dtype", ["int", "int32"])
    @pytest.mark.parametrize(
        "mode, per_sample_weights", [("mean", False), ("sum", False), ("sum", True)]
    )
    @pytest.mark.xfail(
        condition=platform.system() == "Darwin" and platform.machine() == "arm64",
        reason="Ticket - 122715",
    )
    # TracerWarning comes from inside torch.nn.functional.embedding_bag (size check on
    # per_sample_weights) which is not actionable at the test level.
    @pytest.mark.filterwarnings("ignore:Converting a tensor to a Python boolean:torch.jit.TracerWarning")
    def test_embedding_bag(
        self,
        ie_device,
        precision,
        ir_version,
        indicies_dtype,
        indicies_size,
        mode,
        per_sample_weights,
    ):
        self._test(
            *self.create_model(mode, per_sample_weights),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={
                "indicies_size": indicies_size,
                "indicies_dtype": indicies_dtype,
                "per_sample_weights": per_sample_weights,
            },
            trace_model=True,
            dynamic_shapes=not per_sample_weights and ie_device != "GPU"
        )


class TestEmbeddingBagPaddingIdx(PytorchLayerTest):
    def _prepare_input(self, case, packed, weighted=False):
        import numpy as np

        weights = np.array(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            dtype=np.float32,
        )

        if weighted:
            if packed:
                indices = np.array([[0, 2], [3, 2], [1, 2]], dtype=np.int64)
                per_sample_weights = np.array(
                    [[2.0, 10.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32
                )
                return indices, weights, per_sample_weights

            indices = np.array([0, 2, 3], dtype=np.int64)
            offsets = np.array([0, 2], dtype=np.int64)
            per_sample_weights = np.array([2.0, 10.0, 3.0], dtype=np.float32)
            return indices, weights, offsets, per_sample_weights

        if packed:
            if case == "all_padding":
                indices = np.array([[2, 2], [2, 2]], dtype=np.int64)
            else:
                indices = np.array([[0, 2], [3, 2], [1, 2]], dtype=np.int64)
            return indices, weights

        if case == "empty_bag":
            indices = np.array([0, 2, 3, 2, 1], dtype=np.int64)
            offsets = np.array([0, 2, 2], dtype=np.int64)
        elif case == "all_padding":
            indices = np.array([2, 2, 2, 2], dtype=np.int64)
            offsets = np.array([0, 2], dtype=np.int64)
        else:
            indices = np.array([0, 2, 3, 2, 1], dtype=np.int64)
            offsets = np.array([0, 2, 4], dtype=np.int64)

        return indices, weights, offsets

    def create_model(self, mode, padding_idx, packed):
        import torch
        import torch.nn.functional as F

        class aten_embedding_bag(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if packed:
                    self.forward = self.forward_packed

            def forward(self, indices, weight, offsets):
                return F.embedding_bag(
                    indices,
                    weight,
                    offsets=offsets,
                    mode=mode,
                    padding_idx=padding_idx,
                )

            def forward_packed(self, indices, weight):
                return F.embedding_bag(
                    indices,
                    weight,
                    mode=mode,
                    padding_idx=padding_idx,
                )

        return aten_embedding_bag(), "aten::embedding_bag"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("mode", ["sum", "mean"])
    @pytest.mark.parametrize(
        "case, padding_idx",
        [
            ("normal", 2),
            ("normal", -2),
            ("normal", -4),
            ("normal", 3),
            ("all_padding", 2),
        ],
    )
    @pytest.mark.parametrize("packed", [False, True])
    def test_embedding_bag_padding_idx(
        self, ie_device, precision, ir_version, mode, case, padding_idx, packed
    ):
        self._test(
            *self.create_model(mode, padding_idx, packed),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={
                "case": case,
                "packed": packed,
            },
            trace_model=True,
            dynamic_shapes=False,
        )

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("mode", ["sum", "mean"])
    def test_embedding_bag_padding_idx_empty_bag(
        self, ie_device, precision, ir_version, mode
    ):
        self._test(
            *self.create_model(mode, 2, False),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={
                "case": "empty_bag",
                "packed": False,
            },
            trace_model=True,
            dynamic_shapes=False,
        )

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("mode", ["sum", "mean"])
    @pytest.mark.parametrize("padding_idx", [None, -1, 2])
    @pytest.mark.parametrize("packed", [False, True])
    def test_embedding_bag_padding_idx_decomposed_export(
        self, ie_device, precision, ir_version, mode, padding_idx, packed
    ):
        # run_decompositions() replaces aten.embedding_bag with aten._embedding_bag,
        # where padding_idx=-1 means "no padding" instead of the last embedding.
        import numpy as np
        import torch
        from openvino import compile_model, convert_model

        model, _ = self.create_model(mode, padding_idx, packed)
        inputs = tuple(
            torch.from_numpy(value) for value in self._prepare_input("normal", packed)
        )
        exported = torch.export.export(model, inputs).run_decompositions()
        targets = [str(node.target) for node in exported.graph.nodes]
        assert any(target.startswith("aten._embedding_bag") for target in targets)

        compiled = compile_model(convert_model(exported), ie_device)
        result = compiled([value.numpy() for value in inputs])[0]
        np.testing.assert_allclose(result, model(*inputs).numpy(), rtol=1e-4, atol=1e-4)

    def create_weighted_model(self, packed=False):
        import torch
        import torch.nn.functional as F

        class aten_embedding_bag_weighted(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if packed:
                    self.forward = self.forward_packed

            def forward(self, indices, weight, offsets, per_sample_weights):
                return F.embedding_bag(
                    indices,
                    weight,
                    offsets=offsets,
                    per_sample_weights=per_sample_weights,
                    mode="sum",
                    padding_idx=2,
                )

            def forward_packed(self, indices, weight, per_sample_weights):
                return F.embedding_bag(
                    indices,
                    weight,
                    per_sample_weights=per_sample_weights,
                    mode="sum",
                    padding_idx=2,
                )

        return aten_embedding_bag_weighted(), "aten::embedding_bag"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("packed", [False, True])
    def test_embedding_bag_padding_idx_weighted_sum(
        self, ie_device, precision, ir_version, packed
    ):
        self._test(
            *self.create_weighted_model(packed),
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input={
                "case": "normal",
                "packed": packed,
                "weighted": True,
            },
            trace_model=True,
            dynamic_shapes=False,
        )
