# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..ort_format_model import utils as ort_format_model_utils
from ..reduced_build_config_parser import parse_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import create_reduced_build_config

_open = open


def _open_with_ascii_default(file, mode="r", **kwargs):
    return _open(file, mode, **{"encoding": "ascii", **kwargs})


# make the default encoding ASCII so that the tests do not depend on the locale
@patch("builtins.open", _open_with_ascii_default)
class TestReducedBuildConfigEncoding(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.config = Path(temp_dir.name) / "required_operators.config"
        self.model = Path("\u7279\u5fb4", "model.onnx")
        self.required_ops = {"ai.onnx": {14: {"Relu"}}}

    def _check_config(self):
        self.assertIn(r"\u7279\u5fb4", self.config.read_text(encoding="ascii"))
        self.assertEqual(parse_config(str(self.config)), (self.required_ops, None))

    def test_config_from_ort_models(self):
        with patch.object(
            ort_format_model_utils, "_extract_ops_and_types_from_ort_models", return_value=(self.required_ops, None)
        ):
            ort_format_model_utils.create_config_from_models([self.model], self.config, False)
        self._check_config()

    def test_config_from_onnx_models(self):
        with patch.object(create_reduced_build_config, "_extract_ops_from_onnx_model", return_value=self.required_ops):
            create_reduced_build_config.create_config_from_onnx_models([self.model], self.config)
        self._check_config()


if __name__ == "__main__":
    unittest.main()
