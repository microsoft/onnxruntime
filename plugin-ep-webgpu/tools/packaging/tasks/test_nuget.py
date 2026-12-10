# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_info import PackagingError

from tasks import nuget


class TestNuGetConfigTest(unittest.TestCase):
    def test_uses_ort_sources_local_feed_and_isolated_packages_folder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ort_config = root / "NuGet.config"
            ort_config.write_text(
                '<?xml version="1.0" encoding="utf-8"?>\n<configuration><packageSources><clear />'
                '<add key="NuGet Official" value="https://api.nuget.org/v3/index.json" />'
                "</packageSources></configuration>",
                encoding="utf-8",
            )
            output = root / "nuget.config"
            nuget._write_test_nuget_config(output, ort_config, root / "feed", root / "packages")

            config = ET.parse(output).getroot()
            self.assertEqual(
                config.find("config/add").attrib, {"key": "globalPackagesFolder", "value": str(root / "packages")}
            )
            sources = config.find("packageSources")
            self.assertEqual(sources[0].tag, "clear")
            self.assertEqual(
                [(e.get("key"), e.get("value")) for e in sources.findall("add")],
                [("local", str(root / "feed")), ("NuGet Official", "https://api.nuget.org/v3/index.json")],
            )


class PackageVersionTest(unittest.TestCase):
    def test_gets_version_from_nupkg_name(self):
        for version in ("1.2.3", "1.2.3-dev.20260102030405"):
            with self.subTest(version=version):
                self.assertEqual(
                    nuget._package_version_from_nupkg(Path(f"Microsoft.ML.OnnxRuntime.EP.WebGpu.{version}.nupkg")),
                    version,
                )
        with self.assertRaises(PackagingError):
            nuget._package_version_from_nupkg(Path("Microsoft.ML.OnnxRuntime.EP.WebGpu.Other.1.2.3.nupkg"))


if __name__ == "__main__":
    unittest.main()
