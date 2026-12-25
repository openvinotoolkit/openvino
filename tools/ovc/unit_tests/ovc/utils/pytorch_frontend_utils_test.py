# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import tempfile
import types
import zipfile
from argparse import Namespace
from unittest.mock import MagicMock, patch

from openvino import PartialShape
from openvino.tools.ovc.cli_parser import _InputCutInfo, input_to_input_cut_info
from openvino.tools.ovc.error import Error
from openvino.tools.ovc.moc_frontend.pytorch_frontend_utils import (
    _build_dynamic_shapes,
    _classify_pytorch_zip,
    _is_pytorch_zip,
    _is_torchscript_available,
    can_suggest_dynamo,
    extract_input_info_from_example,
    get_pytorch_decoder,
    get_pytorch_decoder_for_model_on_disk,
)
from unit_tests.ovc.unit_test_with_mocked_telemetry import UnitTestWithMockedTelemetry


class FakeTensor:
    # Stands in for a torch.Tensor: only .shape, .ndim and .dtype are read by
    # extract_input_info_from_example, and "int" is a key pt_to_ov_type_map already
    # maps without needing torch installed.
    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = "int"


class FakeInputModel:
    def __init__(self, example_input):
        self._example_input = example_input
        self._input_signature = None


class TestExtractInputInfoFromExample(UnitTestWithMockedTelemetry):
    def test_dict_example_input_matched_by_name_not_position(self):
        # example_input's dict order ("attention_mask" first) does not match the
        # order the user listed in 'input' ("input_ids" first). Matching by
        # position would swap the two shapes.
        args = Namespace()
        args.input_model = FakeInputModel({
            "attention_mask": FakeTensor((1, 4)),
            "input_ids": FakeTensor((1, 8)),
        })
        args.example_input = None
        args.dynamo = True
        args.input = input_to_input_cut_info(["input_ids", "attention_mask"])

        extract_input_info_from_example(args, args.input)

        shapes_by_name = {inp.name: inp.shape for inp in args.input}
        self.assertEqual(list(shapes_by_name["input_ids"]), [1, 8])
        self.assertEqual(list(shapes_by_name["attention_mask"]), [1, 4])

    def test_unnamed_example_input_still_matches_positionally(self):
        # No names anywhere, and the descriptors carry no shape either, so this
        # actually exercises copying example_input's shape by position, not just
        # echoing a shape the descriptor already had.
        args = Namespace()
        args.input_model = FakeInputModel((FakeTensor((1, 4)), FakeTensor((1, 8))))
        args.example_input = None
        args.dynamo = True
        args.input = [_InputCutInfo(None, None, None, None), _InputCutInfo(None, None, None, None)]

        extract_input_info_from_example(args, args.input)

        self.assertEqual(list(args.input[0].shape), [1, 4])
        self.assertEqual(list(args.input[1].shape), [1, 8])

    def test_unmatched_name_leaves_shape_unset_instead_of_guessing_by_position(self):
        # Both sides are named, but the name sets don't line up (the user mistyped
        # "attn_mask"). Falling back to position here would silently attach
        # "input_ids"'s shape to "attn_mask", so it must stay unset instead.
        args = Namespace()
        args.input_model = FakeInputModel({
            "attention_mask": FakeTensor((1, 4)),
            "input_ids": FakeTensor((1, 8)),
        })
        args.example_input = None
        args.dynamo = True
        args.input = input_to_input_cut_info(["input_ids", "attn_mask"])

        extract_input_info_from_example(args, args.input)

        shapes_by_name = {inp.name: inp.shape for inp in args.input}
        self.assertEqual(list(shapes_by_name["input_ids"]), [1, 8])
        self.assertIsNone(shapes_by_name["attn_mask"])

    def test_named_input_matched_by_name_even_off_its_own_position(self):
        # example_input mixes a plain tensor ("input_ids") with a nested tuple
        # ("past_key_values"): flatten_inputs() drops the name on the nested one,
        # so input_arg ends up [unnamed leaf, ("input_ids", shape)] in that order.
        # The user lists input_ids first, landing it on input_arg's unnamed slot.
        # Matching must still find input_ids by name instead of grabbing whatever
        # sits at that position.
        args = Namespace()
        args.input_model = FakeInputModel({
            "past_key_values": (FakeTensor((1, 2)),),
            "input_ids": FakeTensor((1, 8)),
        })
        args.example_input = None
        args.dynamo = True
        args.input = input_to_input_cut_info(["input_ids", "unused_name"])

        extract_input_info_from_example(args, args.input)

        shapes_by_name = {inp.name: inp.shape for inp in args.input}
        self.assertEqual(list(shapes_by_name["input_ids"]), [1, 8])

    def test_extract_input_info_from_example_matches_named_inputs_by_name(self):
        args = Namespace()
        args.input_model = FakeInputModel({
            "a": FakeTensor((1, 3, 224, 224)),
            "b": FakeTensor((1,)),
        })
        args.example_input = None
        args.dynamo = True
        args.input = input_to_input_cut_info(["b", "a"])

        extract_input_info_from_example(args, args.input)

        shapes_by_name = {inp.name: inp.shape for inp in args.input}
        self.assertEqual(list(shapes_by_name["a"]), [1, 3, 224, 224])
        self.assertEqual(list(shapes_by_name["b"]), [1])


def _make_fake_torch(with_torchscript=True, export_load=None):
    class FakeTorchTensor:
        def __init__(self, shape=(1, 2)):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = "float32"

    class FakeModule:
        def forward(self, x):
            return x

    class FakeScriptFunction:
        pass

    class FakeScriptModule:
        pass

    class FakeExportedProgram:
        pass

    class FakeDim:
        AUTO = object()

    class FakeKey:
        def __init__(self, val):
            self.key = val
            self.idx = val
            self.name = val

    def fake_tree_flatten(obj):
        if isinstance(obj, (tuple, list)):
            leaves = []
            for item in obj:
                sub, _ = fake_tree_flatten(item)
                leaves.extend(sub)
            return leaves, None
        return [obj], None

    def fake_tree_flatten_with_path(obj):
        if isinstance(obj, (tuple, list)):
            items = []
            for i, item in enumerate(obj):
                items.append(((FakeKey(i),), item))
            return items, len(obj)
        return [((), obj)], None

    def fake_tree_unflatten(leaves, spec):
        if spec is None:
            return leaves[0]
        return tuple(leaves)

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = FakeTorchTensor
    torch_mod.nn = types.SimpleNamespace(Module=FakeModule)
    if with_torchscript:
        torch_mod.jit = types.SimpleNamespace(
            script=lambda m: m,
            load=lambda p: None,
            ScriptFunction=FakeScriptFunction,
            ScriptModule=FakeScriptModule,
        )
    else:
        torch_mod.jit = types.SimpleNamespace(
            ScriptFunction=FakeScriptFunction,
            ScriptModule=FakeScriptModule,
        )

    export_mod = types.ModuleType("torch.export")
    export_mod.ExportedProgram = FakeExportedProgram
    export_mod.Dim = FakeDim
    export_mod.load = export_load if export_load is not None else MagicMock(side_effect=RuntimeError("load failed"))
    torch_mod.export = export_mod

    utils_mod = types.ModuleType("torch.utils")
    pytree_mod = types.ModuleType("torch.utils._pytree")
    pytree_mod.GetAttrKey = FakeKey
    pytree_mod.MappingKey = FakeKey
    pytree_mod.SequenceKey = FakeKey
    pytree_mod.tree_flatten = fake_tree_flatten
    pytree_mod.tree_flatten_with_path = fake_tree_flatten_with_path
    pytree_mod.tree_unflatten = fake_tree_unflatten
    utils_mod._pytree = pytree_mod
    torch_mod.utils = utils_mod

    class FakeTSDecoder:
        def __init__(self, *args, **kwargs):
            raise AssertionError("TorchScriptPythonDecoder must not be instantiated")

    class FakeFXDecoder:
        @staticmethod
        def _disambiguate_leaf_names(names, is_nested):
            return names

    ts_decoder_mod = types.ModuleType("openvino.frontend.pytorch.ts_decoder")
    ts_decoder_mod.TorchScriptPythonDecoder = FakeTSDecoder
    fx_decoder_mod = types.ModuleType("openvino.frontend.pytorch.fx_decoder")
    fx_decoder_mod.TorchFXPythonDecoder = FakeFXDecoder
    mod_ext_mod = types.ModuleType("openvino.frontend.pytorch.module_extension")
    mod_ext_mod.ModuleExtension = type("ModuleExtension", (), {})

    modules = {
        "torch": torch_mod,
        "torch.export": export_mod,
        "torch.utils": utils_mod,
        "torch.utils._pytree": pytree_mod,
        "openvino.frontend.pytorch.ts_decoder": ts_decoder_mod,
        "openvino.frontend.pytorch.fx_decoder": fx_decoder_mod,
        "openvino.frontend.pytorch.module_extension": mod_ext_mod,
    }
    return torch_mod, modules


def _write_zip(path, entries):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries:
            zf.writestr(name, data)


class TestPyTorch216ErrorHandling(UnitTestWithMockedTelemetry):
    def test_is_torchscript_available(self):
        torch_with_ts, _ = _make_fake_torch(with_torchscript=True)
        torch_no_ts, _ = _make_fake_torch(with_torchscript=False)

        self.assertTrue(_is_torchscript_available(torch_with_ts))
        self.assertFalse(_is_torchscript_available(torch_no_ts))
        with patch.dict(sys.modules, {"torch": None}):
            self.assertFalse(_is_torchscript_available())
        with patch.dict(sys.modules, {"torch": torch_no_ts}):
            self.assertFalse(_is_torchscript_available())

    def test_classify_and_is_pytorch_zip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ts_zip = os.path.join(tmpdir, "ts.pt")
            _write_zip(ts_zip, [("model/data.pkl", b"pkl"), ("model/constants.pkl", b"const")])
            self.assertEqual(_classify_pytorch_zip(ts_zip), "torchscript")
            self.assertTrue(_is_pytorch_zip(ts_zip))

            pt2_zip = os.path.join(tmpdir, "model.pt2")
            _write_zip(pt2_zip, [("m/archive_format", b"pt2")])
            self.assertEqual(_classify_pytorch_zip(pt2_zip), "exported")
            self.assertTrue(_is_pytorch_zip(pt2_zip))

            # Priority check: legacy ExportedProgram with data.pkl listed before serialized_*.json
            legacy_zip = os.path.join(tmpdir, "legacy.pt2")
            _write_zip(legacy_zip, [("m/data.pkl", b"pkl"), ("m/serialized_state_dict.json", b"{}")])
            self.assertEqual(_classify_pytorch_zip(legacy_zip), "exported")
            self.assertTrue(_is_pytorch_zip(legacy_zip))

            pickle_zip = os.path.join(tmpdir, "sd.pt")
            _write_zip(pickle_zip, [("sd/data.pkl", b"pkl")])
            self.assertEqual(_classify_pytorch_zip(pickle_zip), "pickle")
            self.assertTrue(_is_pytorch_zip(pickle_zip))

            unrelated_zip = os.path.join(tmpdir, "other.zip")
            _write_zip(unrelated_zip, [("readme.txt", b"hello")])
            self.assertIsNone(_classify_pytorch_zip(unrelated_zip))
            self.assertFalse(_is_pytorch_zip(unrelated_zip))

            oversized_zip = os.path.join(tmpdir, "oversized.zip")
            _write_zip(oversized_zip, [("m/archive_format", b"pt2" + b"x" * 32)])
            self.assertIsNone(_classify_pytorch_zip(oversized_zip))
            self.assertFalse(_is_pytorch_zip(oversized_zip))

            non_zip = os.path.join(tmpdir, "plain.bin")
            with open(non_zip, "wb") as fh:
                fh.write(b"not a zip")
            self.assertIsNone(_classify_pytorch_zip(non_zip))
            self.assertFalse(_is_pytorch_zip(non_zip))

    def test_can_suggest_dynamo(self):
        torch_with_ts, modules_ts = _make_fake_torch(with_torchscript=True)
        model_ts = torch_with_ts.nn.Module()
        with patch.dict(sys.modules, modules_ts):
            self.assertTrue(can_suggest_dynamo(model_ts, {"dynamo": False}))
            self.assertFalse(can_suggest_dynamo(model_ts, {"dynamo": True}))

        torch_no_ts, modules_no_ts = _make_fake_torch(with_torchscript=False)
        model_no_ts = torch_no_ts.nn.Module()
        with patch.dict(sys.modules, modules_no_ts):
            self.assertFalse(can_suggest_dynamo(model_no_ts, {"dynamo": False}))

    def test_get_pytorch_decoder_missing_example_input(self):
        torch_with_ts, modules_ts = _make_fake_torch(with_torchscript=True)
        with patch.dict(sys.modules, modules_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_with_ts.nn.Module(), None, {"dynamo": True})
            self.assertIn("pass dynamo=False", str(ctx.exception))

        torch_no_ts, modules_no_ts = _make_fake_torch(with_torchscript=False)
        with patch.dict(sys.modules, modules_no_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_no_ts.nn.Module(), None, {"dynamo": True})
            self.assertEqual(str(ctx.exception), "example_input is required to convert a PyTorch model with torch.export.")
            self.assertNotIn("dynamo=False", str(ctx.exception))

    def test_get_pytorch_decoder_aliased_example_input(self):
        torch_with_ts, modules_ts = _make_fake_torch(with_torchscript=True)
        t_ts = torch_with_ts.Tensor((1, 2))
        with patch.dict(sys.modules, modules_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_with_ts.nn.Module(), (t_ts, t_ts), {"dynamo": True})
            self.assertIn("or use dynamo=False", str(ctx.exception))

        torch_no_ts, modules_no_ts = _make_fake_torch(with_torchscript=False)
        t_no_ts = torch_no_ts.Tensor((1, 2))
        with patch.dict(sys.modules, modules_no_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_no_ts.nn.Module(), (t_no_ts, t_no_ts), {"dynamo": True})
            self.assertIn("Provide separate tensors.", str(ctx.exception))
            self.assertNotIn("dynamo=False", str(ctx.exception))

    def test_get_pytorch_decoder_dynamo_false_without_torchscript(self):
        torch_no_ts, modules_no_ts = _make_fake_torch(with_torchscript=False)
        with patch.dict(sys.modules, modules_no_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_no_ts.nn.Module(), torch_no_ts.Tensor((1, 2)), {"dynamo": False})
            self.assertIn("PyTorch >= 2.16", str(ctx.exception))
            self.assertIn("torch.export", str(ctx.exception))

    def test_get_pytorch_decoder_script_function(self):
        torch_with_ts, modules_ts = _make_fake_torch(with_torchscript=True)
        with patch.dict(sys.modules, modules_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_with_ts.jit.ScriptFunction(), None, {"dynamo": True})
            self.assertEqual(
                str(ctx.exception),
                "torch.export does not support torch.jit.ScriptFunction; pass dynamo=False to use TorchScript.",
            )

        torch_no_ts, modules_no_ts = _make_fake_torch(with_torchscript=False)
        with patch.dict(sys.modules, modules_no_ts):
            with self.assertRaises(Error) as ctx:
                get_pytorch_decoder(torch_no_ts.jit.ScriptFunction(), None, {"dynamo": True})
            self.assertEqual(str(ctx.exception), "torch.export does not support torch.jit.ScriptFunction.")
            self.assertNotIn("dynamo=False", str(ctx.exception))

    def test_build_dynamic_shapes_error_messages(self):
        unranked_spec = [_InputCutInfo(None, PartialShape.dynamic(), None, None)]
        static_spec = [_InputCutInfo(None, PartialShape([2, 3]), None, None)]

        torch_with_ts, modules_ts = _make_fake_torch(with_torchscript=True)
        with patch.dict(sys.modules, modules_ts):
            with self.assertRaises(Error) as ctx:
                _build_dynamic_shapes(torch_with_ts.Tensor((1, 3)), input_specs=unranked_spec)
            self.assertIn("dynamo=False", str(ctx.exception))
            with self.assertRaises(Error) as ctx:
                _build_dynamic_shapes(torch_with_ts.Tensor((1, 3)), input_specs=static_spec)
            self.assertIn("dynamo=False", str(ctx.exception))

        torch_no_ts, modules_no_ts = _make_fake_torch(with_torchscript=False)
        with patch.dict(sys.modules, modules_no_ts):
            with self.assertRaises(Error) as ctx:
                _build_dynamic_shapes(torch_no_ts.Tensor((1, 3)), input_specs=unranked_spec)
            self.assertNotIn("dynamo=False", str(ctx.exception))
            with self.assertRaises(Error) as ctx:
                _build_dynamic_shapes(torch_no_ts.Tensor((1, 3)), input_specs=static_spec)
            self.assertNotIn("dynamo=False", str(ctx.exception))

    def test_decoder_for_model_on_disk_without_jit_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ts_zip = os.path.join(tmpdir, "ts.pt")
            _write_zip(ts_zip, [("model/data.pkl", b"pkl"), ("model/constants.pkl", b"const")])

            pt2_zip = os.path.join(tmpdir, "corrupt.pt2")
            _write_zip(pt2_zip, [("m/archive_format", b"pt2"), ("m/bad", b"corrupt")])

            pickle_zip = os.path.join(tmpdir, "state_dict.pt")
            _write_zip(pickle_zip, [("sd/data.pkl", b"pkl")])

            export_load_mock = MagicMock(side_effect=RuntimeError("cannot deserialize"))
            _, modules_no_ts = _make_fake_torch(with_torchscript=False, export_load=export_load_mock)

            with patch.dict(sys.modules, modules_no_ts):
                argv = Namespace(input_model=ts_zip)
                with self.assertRaises(Error) as ctx:
                    get_pytorch_decoder_for_model_on_disk(argv, {})
                self.assertIn("PyTorch >= 2.16", str(ctx.exception))
                self.assertIn("torch.export.save()", str(ctx.exception))
                export_load_mock.assert_not_called()

                argv = Namespace(input_model=pt2_zip)
                self.assertFalse(get_pytorch_decoder_for_model_on_disk(argv, {}))
                export_load_mock.assert_called_once_with(pt2_zip)

                export_load_mock.reset_mock()
                argv = Namespace(input_model=pickle_zip)
                self.assertFalse(get_pytorch_decoder_for_model_on_disk(argv, {}))
                export_load_mock.assert_called_once_with(pickle_zip)
