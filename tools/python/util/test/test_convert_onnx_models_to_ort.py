# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

try:
    from ..convert_onnx_models_to_ort import OptimizationStyle, convert_onnx_models_to_ort
except ModuleNotFoundError as error:
    if error.name not in {"onnxruntime", "onnxruntime.capi"}:
        raise
    raise unittest.SkipTest("Conversion requires built ONNX Runtime Python bindings") from error


class TestConvertOnnxModelsToOrt(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "Requires POSIX directory permissions")
    def test_runtime_conversion_with_read_only_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            output = Path(tmp) / "output"
            model = source / "relu.onnx"
            graph = helper.make_graph(
                [helper.make_node("Relu", ["X"], ["Y"])],
                "relu",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])],
            )
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), model)
            source.chmod(0o555)
            try:
                if os.access(source, os.W_OK):
                    self.skipTest("Input directory is still writable")
                convert_onnx_models_to_ort(model, output, [OptimizationStyle.Runtime])
                (config,) = output.glob("*.config")
                self.assertIn("Relu", config.read_text())
            finally:
                source.chmod(0o755)
