# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import unittest
from pathlib import Path

SETUP_PY = Path(__file__).resolve().parents[3] / "python" / "setup.py"


def load_setup_module():
    spec = importlib.util.spec_from_file_location("onnxruntime_ep_webgpu_setup", SETUP_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MacosPlatformTagTest(unittest.TestCase):
    def test_replaces_interpreter_architecture_and_keeps_minimum_version(self):
        setup_module = load_setup_module()
        for plat in ("macosx_14_0_universal2", "macosx_14_0_x86_64", "macosx_14_0_arm64"):
            with self.subTest(plat=plat):
                self.assertEqual(setup_module._macos_platform_tag_for_machine(plat, "arm64"), "macosx_14_0_arm64")
        self.assertEqual(
            setup_module._macos_platform_tag_for_machine("macosx_11_0_universal2", "x86_64"), "macosx_11_0_x86_64"
        )

    def test_rejects_non_macos_tag(self):
        with self.assertRaises(ValueError):
            load_setup_module()._macos_platform_tag_for_machine("linux_x86_64", "arm64")


if __name__ == "__main__":
    unittest.main()
