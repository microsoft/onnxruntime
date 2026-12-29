# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import PackagingError
from build_info import BUILD_INFO_FILENAME, BuildInfo, write_build_info

from tasks.foundry_local import package_foundry_local_zips

INFO = BuildInfo(
    package_version="1.2.3-dev.20260102030405+abcdef12",
    python_package_version="1.2.3.dev20260102030405",
    version_type="dev",
    config="Release",
    source_commit="abcdef12" * 5,
    build_id="build-1",
)
FILENAME_VERSION = "1.2.3.dev.20260102030405.abcdef12"

PLATFORM_FILES = {
    "win-x64": [
        "onnxruntime_providers_webgpu.dll",
        "onnxruntime_providers_webgpu.pdb",
        "dxcompiler.dll",
        "D3D12/D3D12Core.dll",
        "D3D12/d3d12SDKLayers.dll",
    ],
    "linux-x64": ["libonnxruntime_providers_webgpu.so"],
}


class PackageFoundryLocalZipsTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.binaries_dir = self.root / "binaries"
        self.output_dir = self.root / "output"
        for platform_id, files in PLATFORM_FILES.items():
            platform_dir = self.binaries_dir / platform_id
            for name in files:
                path = platform_dir / "bin" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            write_build_info(INFO.with_platform(platform_id), platform_dir / BUILD_INFO_FILENAME)

    def test_creates_zip_per_platform_and_version_marker(self):
        package_foundry_local_zips(self.binaries_dir, self.output_dir, list(PLATFORM_FILES))

        self.assertEqual(
            sorted(p.relative_to(self.output_dir).as_posix() for p in self.output_dir.rglob("*") if p.is_file()),
            [
                f"version/{FILENAME_VERSION}",
                f"webgpu_ep_{FILENAME_VERSION}_linux-x64.zip",
                f"webgpu_ep_{FILENAME_VERSION}_win-x64.zip",
            ],
        )
        expected_entries = {
            "win-x64": [
                "D3D12/D3D12Core.dll",
                "D3D12/d3d12SDKLayers.dll",
                "dxcompiler.dll",
                "onnxruntime_providers_webgpu.dll",
                "version.json",
            ],
            "linux-x64": ["libonnxruntime_providers_webgpu.so", "version.json"],
        }
        for platform_id, entries in expected_entries.items():
            with zipfile.ZipFile(self.output_dir / f"webgpu_ep_{FILENAME_VERSION}_{platform_id}.zip") as archive:
                self.assertEqual(sorted(archive.namelist()), entries)
                self.assertEqual(json.loads(archive.read("version.json")), {"version": INFO.package_version})
                self.assertEqual(archive.read(entries[-2]), entries[-2].encode())

    def test_requires_platform_binaries(self):
        for missing in ("onnxruntime_providers_webgpu.dll", "D3D12/D3D12Core.dll"):
            with self.subTest(missing=missing):
                path = self.binaries_dir / "win-x64" / "bin" / missing
                content = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(PackagingError, f"Missing binaries for win-x64 .*{missing}"):
                    package_foundry_local_zips(self.binaries_dir, self.output_dir, ["win-x64"])
                self.assertFalse(self.output_dir.exists())
                path.write_bytes(content)


if __name__ == "__main__":
    unittest.main()
