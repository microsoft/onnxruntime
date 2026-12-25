#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import io
import json
import re
import sys
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import op_registration_utils
from reduce_op_kernels import ORT_ROOT, _ExcludingRegistrationProcessor
from util.ort_format_model import GloballyAllowedTypesOpTypeImplFilter, OperatorTypeUsageManager
from util.reduced_build_config_parser import parse_config

_DEFAULT_REQUIRED_OPS = object()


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


if __name__ == "__main__":
    unittest.main()
