# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import tempfile
import unittest
from pathlib import Path

from ..reduced_build_config_parser import parse_config


class ReducedBuildConfigParserTest(unittest.TestCase):
    def test_operator_updates_are_scoped_to_each_opset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = Path(tmpdir) / "required_ops.config"
            config.write_text("ai.onnx;11,12;Add\nai.onnx;11;Cast\nai.onnx;12;Clip\n", encoding="utf-8")
            required_ops, _ = parse_config(str(config))

        self.assertEqual(required_ops, {"ai.onnx": {11: {"Add", "Cast"}, 12: {"Add", "Clip"}}})
