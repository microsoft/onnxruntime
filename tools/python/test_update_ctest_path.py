#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.python.update_ctest_path import replace_ctest_paths, update_ctest_paths


class CTestPathReplacementTest(unittest.TestCase):
    def test_overlapping_roots_and_tools_are_replaced_without_cascading(self):
        replacements = {
            "C:/producer": "C:/producer/consumer",
            "C:/producer/build": "D:/build",
            "C:/producer/python/python.exe": "D:/Python/python.exe",
            "C:/producer/cmake/cmake.exe": "D:/CMake/cmake.exe",
        }
        paths = [*replacements, "C:/unrelated/test.exe"]
        text = "\n".join(paths + [path.replace("/", "\\\\") for path in paths])
        expected = "\n".join(
            [*replacements.values(), paths[-1], *replacements.values(), paths[-1].replace("/", "\\\\")]
        )
        self.assertEqual(replace_ctest_paths(text, replacements), expected)

    def test_paths_and_replacement_values_are_literal(self):
        self.assertEqual(
            replace_ctest_paths('add_test("C:/build[1]/test.exe")', {"C:/build[1]": r"D:/new\1"}),
            'add_test("D:/new\\1/test.exe")',
        )

    def test_header_based_updater_preserves_interface_and_relocates_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            ctest_file = Path(directory) / "CTestTestfile.cmake"
            ctest_file.write_text(
                "# Source directory: C:/producer/cmake\n"
                "# Build directory: C:/producer/build\n"
                'add_test(test "C:/producer/build/test.exe" "C:\\\\producer/data")\n',
                encoding="utf-8",
            )
            update_ctest_paths(ctest_file, Path("new-source"), Path("new-build"))
            self.assertEqual(
                ctest_file.read_text(encoding="utf-8"),
                "# Source directory: new-source/cmake\n"
                "# Build directory: new-build\n"
                'add_test(test "new-build/test.exe" "new-source/data")\n',
            )
            self.assertFalse(ctest_file.with_suffix(".cmake.tmp").exists())

    def test_subdirectory_files_are_relocated(self):
        with tempfile.TemporaryDirectory() as directory:
            ctest_file = Path(directory) / "CTestTestfile.cmake"
            ctest_file.write_text(
                '# Source directory: C:/producer/cmake\n# Build directory: C:/producer/build\nsubdirs("library")\n',
                encoding="utf-8",
            )
            nested = Path(directory) / "library" / "CTestTestfile.cmake"
            nested.parent.mkdir()
            nested.write_text(
                "# Source directory: C:/producer/library\n"
                "# Build directory: C:/producer/build/library\n"
                'add_test(unit "C:/producer/build/library/unit.exe" "C:/producer/library/data")\n',
                encoding="utf-8",
            )
            update_ctest_paths(ctest_file, Path("new-source"), Path("new-build"))
            self.assertEqual(
                nested.read_text(encoding="utf-8"),
                "# Source directory: new-source/library\n"
                "# Build directory: new-build/library\n"
                'add_test(unit "new-build/library/unit.exe" "new-source/library/data")\n',
            )
            self.assertEqual(
                ctest_file.read_text(encoding="utf-8"),
                '# Source directory: new-source/cmake\n# Build directory: new-build\nsubdirs("library")\n',
            )

    def test_failure_partway_says_to_restore_the_build_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            ctest_file = Path(directory) / "CTestTestfile.cmake"
            ctest_file.write_text(
                "# Source directory: C:/producer/cmake\n# Build directory: C:/producer/build\n", encoding="utf-8"
            )
            for name in ("a", "b"):
                (Path(directory) / name).mkdir()
                (Path(directory) / name / "CTestTestfile.cmake").write_text(
                    f'add_test({name} "C:/producer/build/{name}.exe")\n', encoding="utf-8"
                )
            real_replace = os.replace

            # Replacing b's file fails. Files are updated in sorted order, so a's comes first.
            def replace_failing_for_b(source, destination):
                if Path(destination).parent.name == "b":
                    raise OSError("injected failure")
                real_replace(source, destination)

            stderr = io.StringIO()
            with (
                patch("tools.python.update_ctest_path.os.replace", side_effect=replace_failing_for_b),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                update_ctest_paths(ctest_file, Path("new-source"), Path("new-build"))
            self.assertIn(
                "new-build/a.exe", (Path(directory) / "a" / "CTestTestfile.cmake").read_text(encoding="utf-8")
            )
            self.assertIn("restore the build tree", stderr.getvalue())
            self.assertFalse((Path(directory) / "b" / "CTestTestfile.cmake.tmp").exists())


if __name__ == "__main__":
    unittest.main()
