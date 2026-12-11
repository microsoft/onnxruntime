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

PACKAGE_ID = "Microsoft.ML.OnnxRuntime.EP.WebGpu"


class TestNuGetConfigTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.source_config = self.root / "configs" / "NuGet.config"
        self.source_config.parent.mkdir()
        self.output = self.root / "nuget.config"

    def write_test_config(self, source_config_text):
        self.source_config.write_text(source_config_text, encoding="utf-8")
        nuget._write_test_nuget_config(self.output, self.source_config, self.root / "feed", self.root / "packages")
        return ET.parse(self.output).getroot()

    def mapping(self, config):
        return {
            source.get("key"): [package.get("pattern") for package in source.findall("package")]
            for source in config.findall("packageSourceMapping/packageSource")
        }

    def test_keeps_source_settings_and_isolates_plugin_package(self):
        config = self.write_test_config(
            '<?xml version="1.0" encoding="utf-8"?>\n<configuration>'
            '<config><add key="globalPackagesFolder" value="shared" /></config>'
            '<packageSources><add key="remote" value="https://example.test/index.json" />'
            '<add key="mirror" value="../mirror" /></packageSources>'
            '<packageSourceCredentials><remote><add key="Username" value="user" /></remote>'
            "</packageSourceCredentials></configuration>"
        )

        sources = config.find("packageSources")
        self.assertEqual(sources[0].tag, "clear")
        self.assertEqual(
            [(e.get("key"), e.get("value")) for e in sources.findall("add")],
            [
                ("remote", "https://example.test/index.json"),
                ("mirror", str((self.root / "mirror").resolve())),
                (nuget._TEST_LOCAL_FEED_KEY, str(self.root / "feed")),
            ],
        )
        self.assertEqual(
            [e.attrib for e in config.findall("config/add")],
            [{"key": "globalPackagesFolder", "value": str(self.root / "packages")}],
        )
        self.assertEqual(config.find("packageSourceCredentials/remote/add").get("value"), "user")
        self.assertEqual(
            self.mapping(config), {"remote": ["*"], "mirror": ["*"], nuget._TEST_LOCAL_FEED_KEY: [PACKAGE_ID]}
        )

    def test_maps_plugin_package_only_to_local_feed_with_existing_mappings(self):
        config = self.write_test_config(
            '<?xml version="1.0" encoding="utf-8"?>\n<configuration><packageSources><clear />'
            '<add key="remote" value="https://example.test/index.json" /></packageSources>'
            '<packageSourceMapping><packageSource key="remote">'
            f'<package pattern="Microsoft.*" /><package pattern="{PACKAGE_ID}" />'
            "</packageSource></packageSourceMapping></configuration>"
        )

        self.assertEqual(len(config.findall("packageSources/clear")), 1)
        self.assertEqual(self.mapping(config), {"remote": ["Microsoft.*"], nuget._TEST_LOCAL_FEED_KEY: [PACKAGE_ID]})


class PackageVersionTest(unittest.TestCase):
    def test_gets_version_from_nupkg_name(self):
        for version in ("1.2.3", "1.2.3-dev.20260102030405"):
            with self.subTest(version=version):
                self.assertEqual(nuget._package_version_from_nupkg(Path(f"{PACKAGE_ID}.{version}.nupkg")), version)
        with self.assertRaises(PackagingError):
            nuget._package_version_from_nupkg(Path(f"{PACKAGE_ID}.Other.1.2.3.nupkg"))


if __name__ == "__main__":
    unittest.main()
