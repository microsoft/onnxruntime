# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import PackagingError
from build_info import BUILD_INFO_FILENAME, BuildInfo, write_build_info

from tasks import wheel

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


class PackageWheelTargetPlatformTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.binaries_dir = self.root / "binaries"
        self.output_dir = self.root / "wheel"

    def package(self, host_platform, target_platform):
        info = BuildInfo("1.2.3", "1.2.3", "release", "Release", "a" * 40, "build-1", target_platform)
        write_build_info(info, self.binaries_dir / target_platform / BUILD_INFO_FILENAME)
        with (
            unittest.mock.patch.object(wheel, "get_host_platform", return_value=host_platform),
            unittest.mock.patch.object(wheel, "create_venv", return_value=(Path("python"), {})),
            unittest.mock.patch.object(wheel, "find_single_file"),
            unittest.mock.patch.object(wheel, "run_command") as run_command,
        ):
            wheel.package_wheel(self.binaries_dir, self.output_dir, target_platform)
        return [str(arg) for arg in run_command.call_args_list[-1].args[0]]

    def test_packages_windows_arm64_wheel_on_windows_x64(self):
        command = self.package("win-x64", "win-arm64")
        self.assertEqual(command[command.index("--platform-tag") + 1], "win_arm64")
        self.assertEqual(Path(command[command.index("--binary-dir") + 1]), self.binaries_dir / "win-arm64" / "bin")
        self.assertIn("--use-dawn-agility-sdk", command)

    def test_uses_default_platform_tag_for_host_platform(self):
        self.assertNotIn("--platform-tag", self.package("win-x64", "win-x64"))

    def test_rejects_packaging_for_another_non_windows_platform(self):
        with self.assertRaisesRegex(PackagingError, "isn't supported"):
            self.package("linux-x64", "linux-arm64")
        self.assertFalse(self.output_dir.exists())


if __name__ == "__main__":
    unittest.main()
