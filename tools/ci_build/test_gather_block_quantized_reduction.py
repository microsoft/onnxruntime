#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import io
import json
import re
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import flatbuffers

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "onnxruntime/core/flatbuffers"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import op_registration_utils
import ort_flatbuffers_py.fbs as fbs
from reduce_op_kernels import ORT_ROOT, _ExcludingRegistrationProcessor
from util.ort_format_model import GloballyAllowedTypesOpTypeImplFilter, OperatorTypeUsageManager
from util.ort_format_model.types import FbsTypeInfo
from util.ort_format_model.utils import create_config_from_models
from util.reduced_build_config_parser import parse_config

_DEFAULT_REQUIRED_OPS = object()


def _build_tensor_type_info(builder: flatbuffers.Builder, elem_type: int) -> int:
    fbs.TensorTypeAndShape.Start(builder)
    fbs.TensorTypeAndShape.AddElemType(builder, elem_type)
    tensor_type = fbs.TensorTypeAndShape.End(builder)

    fbs.TypeInfo.Start(builder)
    fbs.TypeInfo.AddValueType(builder, fbs.TypeInfoValue.TypeInfoValue.tensor_type)
    fbs.TypeInfo.AddValue(builder, tensor_type)
    return fbs.TypeInfo.End(builder)


def _build_gather_block_quantized_ort_model(data_elem_type: int, index_elem_type: int) -> bytes:
    builder = flatbuffers.Builder(512)

    data_name = builder.CreateString("data")
    indices_name = builder.CreateString("indices")
    scales_name = builder.CreateString("scales")
    output_name = builder.CreateString("output")

    data_type = _build_tensor_type_info(builder, data_elem_type)
    indices_type = _build_tensor_type_info(builder, index_elem_type)
    scales_type = _build_tensor_type_info(builder, fbs.TensorDataType.TensorDataType.FLOAT)
    output_type = _build_tensor_type_info(builder, fbs.TensorDataType.TensorDataType.FLOAT)

    node_args = []
    for name, type_info in (
        (data_name, data_type),
        (indices_name, indices_type),
        (scales_name, scales_type),
        (output_name, output_type),
    ):
        fbs.ValueInfo.Start(builder)
        fbs.ValueInfo.AddName(builder, name)
        fbs.ValueInfo.AddType(builder, type_info)
        node_args.append(fbs.ValueInfo.End(builder))

    fbs.Graph.StartNodeArgsVector(builder, len(node_args))
    for arg in reversed(node_args):
        builder.PrependUOffsetTRelative(arg)
    node_args_vec = builder.EndVector()

    node_name = builder.CreateString("gbq")
    domain = builder.CreateString("com.microsoft")
    op_type = builder.CreateString("GatherBlockQuantized")

    fbs.Node.StartInputsVector(builder, 3)
    for inp in (scales_name, indices_name, data_name):
        builder.PrependUOffsetTRelative(inp)
    inputs_vec = builder.EndVector()

    fbs.Node.StartOutputsVector(builder, 1)
    builder.PrependUOffsetTRelative(output_name)
    outputs_vec = builder.EndVector()

    fbs.Node.Start(builder)
    fbs.Node.AddName(builder, node_name)
    fbs.Node.AddDomain(builder, domain)
    fbs.Node.AddSinceVersion(builder, 1)
    fbs.Node.AddOpType(builder, op_type)
    fbs.Node.AddInputs(builder, inputs_vec)
    fbs.Node.AddOutputs(builder, outputs_vec)
    node = fbs.Node.End(builder)

    fbs.Graph.StartNodesVector(builder, 1)
    builder.PrependUOffsetTRelative(node)
    nodes_vec = builder.EndVector()

    fbs.Graph.Start(builder)
    fbs.Graph.AddNodeArgs(builder, node_args_vec)
    fbs.Graph.AddNodes(builder, nodes_vec)
    graph = fbs.Graph.End(builder)

    fbs.Model.Start(builder)
    fbs.Model.AddGraph(builder, graph)
    model = fbs.Model.End(builder)

    fbs.InferenceSession.Start(builder)
    fbs.InferenceSession.AddModel(builder, model)
    session = fbs.InferenceSession.End(builder)

    builder.Finish(session, file_identifier=b"ORTM")
    return bytes(builder.Output())


class GatherBlockQuantizedReductionTest(unittest.TestCase):
    int_data_types = ("uint8_t", "UInt4x2", "Int4x2")
    float8_data_types = ("Float8E4M3FN", "Float8E4M3FNUZ", "Float8E5M2", "Float8E5M2FNUZ")
    float4_data_types = ("Float4E2M1x2",)
    data_types = int_data_types + float8_data_types + float4_data_types
    index_types = ("int32_t", "int64_t")

    def _enabled_cpu_registrations(self, type_filter, required_ops=_DEFAULT_REQUIRED_OPS):
        output = io.StringIO()
        if required_ops is _DEFAULT_REQUIRED_OPS:
            required_ops = {"com.microsoft": {1: {"GatherBlockQuantized"}}}
        processor = _ExcludingRegistrationProcessor(required_ops, type_filter, output)
        op_registration_utils.process_kernel_registration_file(
            ORT_ROOT / "onnxruntime/contrib_ops/cpu/cpu_contrib_kernels.cc", processor
        )
        registrations = [
            line.strip()
            for line in output.getvalue().splitlines()
            if "BuildKernelCreateInfo<ONNX_OPERATOR_TWO_TYPED_KERNEL_CLASS_NAME(" in line
            and ", GatherBlockQuantized)>" in line
        ]
        self.assertEqual(len(registrations), len(self.data_types) * len(self.index_types))
        return {
            re.search(r",\s*(\w+),\s*(\w+),\s*GatherBlockQuantized\)>", line).groups()
            for line in registrations
            if not line.startswith("//")
        }

    def test_wasm_reduced_types_config_keeps_integer_gather_block_quantized(self):
        required_ops, type_filter = parse_config(
            str(ORT_ROOT / "onnxruntime/wasm/reduced_types.config"), enable_type_reduction=True
        )
        self.assertIsNone(required_ops)
        self.assertIsNotNone(type_filter)
        self.assertEqual(
            self._enabled_cpu_registrations(type_filter, required_ops=None),
            set(product(self.int_data_types, self.index_types)),
        )
        cpp_entries = type_filter.get_cpp_entries()
        self.assertEqual(len(cpp_entries), 1)
        self.assertIn("Int4x2", cpp_entries[0])
        self.assertIn("UInt4x2", cpp_entries[0])

    def test_global_filter_keeps_all_supported_pairs(self):
        allowed = {*self.data_types, *self.index_types}
        type_filter = GloballyAllowedTypesOpTypeImplFilter(allowed)
        self.assertEqual(self._enabled_cpu_registrations(type_filter), set(product(self.data_types, self.index_types)))

    def test_global_filter_checks_data_and_index_types_separately(self):
        for data_type, index_type in product(self.data_types, self.index_types):
            with self.subTest(data_type=data_type, index_type=index_type):
                type_filter = GloballyAllowedTypesOpTypeImplFilter({data_type, index_type})
                self.assertEqual(self._enabled_cpu_registrations(type_filter), {(data_type, index_type)})

    def test_global_filter_rejects_pairs_with_a_disallowed_type(self):
        for allowed in (set(self.data_types), set(self.index_types)):
            with self.subTest(allowed=allowed):
                self.assertEqual(self._enabled_cpu_registrations(GloballyAllowedTypesOpTypeImplFilter(allowed)), set())

    def test_global_filter_accepts_extended_cpp_types_and_rejects_invalid_types(self):
        extended = {"Int4x2", "UInt4x2", "Int2x4", "UInt2x4", "Float4E2M1x2", "Float8E8M0"}
        type_filter = GloballyAllowedTypesOpTypeImplFilter(extended)
        self.assertEqual(type_filter.global_type_list(), extended)
        with self.assertRaises(ValueError):
            GloballyAllowedTypesOpTypeImplFilter({"not_a_valid_type"})

    def test_global_filter_handles_unregistered_two_typed_op(self):
        type_filter = GloballyAllowedTypesOpTypeImplFilter({"uint8_t", "int32_t", "std::string"})
        self.assertTrue(
            type_filter.is_typed_registration_needed("com.microsoft", "UnregisteredTwoTypedOp", "uint8_t, int32_t")
        )
        self.assertTrue(
            type_filter.is_typed_registration_needed("com.microsoft", "UnregisteredTwoTypedOp", "string, int32_t")
        )
        self.assertFalse(
            type_filter.is_typed_registration_needed("com.microsoft", "UnregisteredTwoTypedOp", "uint8_t, int64_t")
        )
        self.assertFalse(
            type_filter.is_typed_registration_needed("com.microsoft", "UnregisteredTwoTypedOp", "float, int32_t")
        )

    def test_model_filter_preserves_selected_pair(self):
        for data_type, index_type in product(self.data_types, self.index_types):
            with self.subTest(data_type=data_type, index_type=index_type):
                entry = json.dumps({"inputs": {"0": [data_type], "1": [index_type]}})
                manager = OperatorTypeUsageManager()
                manager.restore_from_config_entry("com.microsoft", "GatherBlockQuantized", entry)
                type_filter = manager.make_op_type_impl_filter()
                self.assertEqual(self._enabled_cpu_registrations(type_filter), {(data_type, index_type)})
                self.assertEqual(
                    json.loads(manager.get_config_entry("com.microsoft", "GatherBlockQuantized")), json.loads(entry)
                )
                self.assertIn(
                    f"ORT_SPECIFY_OP_KERNEL_ARG_ALLOWED_TYPES(kMSDomain, GatherBlockQuantized, Input, 0, {data_type});",
                    type_filter.get_cpp_entries(),
                )
                self.assertIn(
                    f"ORT_SPECIFY_OP_KERNEL_ARG_ALLOWED_TYPES(kMSDomain, GatherBlockQuantized, Input, 1, {index_type});",
                    type_filter.get_cpp_entries(),
                )

    def test_model_filter_without_type_information_keeps_all_pairs(self):
        self.assertEqual(
            self._enabled_cpu_registrations(OperatorTypeUsageManager().make_op_type_impl_filter()),
            set(product(self.data_types, self.index_types)),
        )

    def test_processor_rejects_malformed_registration_type(self):
        type_filter = GloballyAllowedTypesOpTypeImplFilter({"uint8_t", "int32_t"})
        for bad_type in ("uint8_t", "uint8_t, int32_t, float"):
            with self.subTest(bad_type=bad_type), self.assertRaises(ValueError):
                type_filter.is_typed_registration_needed("com.microsoft", "GatherBlockQuantized", bad_type)

    def test_fbs_type_info_decodes_newer_serialized_onnx_element_types(self):
        cases = (
            (21, "UInt4x2"),
            (22, "Int4x2"),
            (23, "Float4E2M1x2"),
            (24, "Float8E8M0"),
            (25, "UInt2x4"),
            (26, "Int2x4"),
        )
        for elem_type, expected_cpp_type in cases:
            with self.subTest(elem_type=elem_type, expected_cpp_type=expected_cpp_type):
                builder = flatbuffers.Builder(128)
                type_info_offset = _build_tensor_type_info(builder, elem_type)
                builder.Finish(type_info_offset)
                type_info = fbs.TypeInfo.TypeInfo.GetRootAs(bytearray(builder.Output()), 0)
                self.assertEqual(FbsTypeInfo.typeinfo_to_str(type_info), expected_cpp_type)

    def test_process_node_and_config_generation_for_4bit_and_uint8_models(self):
        cases = (
            (fbs.TensorDataType.TensorDataType.UINT8, fbs.TensorDataType.TensorDataType.INT32, "uint8_t", "int32_t"),
            (21, fbs.TensorDataType.TensorDataType.INT64, "UInt4x2", "int64_t"),
            (22, fbs.TensorDataType.TensorDataType.INT32, "Int4x2", "int32_t"),
            (23, fbs.TensorDataType.TensorDataType.INT64, "Float4E2M1x2", "int64_t"),
        )
        for data_elem_type, index_elem_type, expected_data_type, expected_index_type in cases:
            with self.subTest(data_type=expected_data_type, index_type=expected_index_type):
                model_bytes = _build_gather_block_quantized_ort_model(data_elem_type, index_elem_type)
                session = fbs.InferenceSession.InferenceSession.GetRootAsInferenceSession(bytearray(model_bytes), 0)
                graph = session.Model().Graph()
                value_name_to_typeinfo = {
                    graph.NodeArgs(i).Name(): graph.NodeArgs(i).Type() for i in range(graph.NodeArgsLength())
                }

                manager = OperatorTypeUsageManager()
                manager.process_node(graph.Nodes(0), value_name_to_typeinfo)
                entry = manager.get_config_entry("com.microsoft", "GatherBlockQuantized")
                self.assertIsNotNone(entry)
                self.assertEqual(
                    json.loads(entry),
                    {"inputs": {"0": [expected_data_type], "1": [expected_index_type]}},
                )

                with tempfile.TemporaryDirectory() as temp_dir:
                    model_path = Path(temp_dir) / "model.ort"
                    config_path = Path(temp_dir) / "required_ops.config"
                    model_path.write_bytes(model_bytes)

                    create_config_from_models([model_path], config_path, enable_type_reduction=True)
                    required_ops, type_filter = parse_config(str(config_path), enable_type_reduction=True)
                    self.assertEqual(required_ops, {"com.microsoft": {1: {"GatherBlockQuantized"}}})
                    self.assertIsNotNone(type_filter)
                    self.assertEqual(
                        self._enabled_cpu_registrations(type_filter, required_ops=required_ops),
                        {(expected_data_type, expected_index_type)},
                    )


if __name__ == "__main__":
    unittest.main()
