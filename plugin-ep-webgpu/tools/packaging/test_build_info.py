# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import dataclasses
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_info

COMMIT = "abcdef12" + "0" * 32
DEV_INFO = build_info.BuildInfo(
    package_version="1.2.3-dev.20260102030405+abcdef12",
    python_package_version="1.2.3.dev20260102030405",
    version_type="dev",
    config="Release",
    source_commit=COMMIT,
    build_id="build-1",
)


class CreateBuildInfoTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        (self.root / "VERSION_NUMBER").write_text("1.2.3\n", encoding="utf-8")
        git = unittest.mock.patch.object(build_info.subprocess, "check_output", side_effect=self.fake_git)
        git.start()
        self.addCleanup(git.stop)

    def fake_git(self, args, cwd, text):
        self.assertEqual(cwd, self.root)
        outputs = {
            ("rev-parse", "HEAD"): COMMIT,
            ("rev-parse", "--short=8", "HEAD"): COMMIT[:8],
            ("show", "-s", "--format=%ct", "HEAD"): "1767323045",
        }
        return outputs[tuple(args[1:])] + "\n"

    def test_dev_version_uses_commit_timestamp_and_sha(self):
        info = build_info.create_build_info("dev", "RelWithDebInfo", plugin_ep_root=self.root)
        self.assertEqual(info.package_version, "1.2.3-dev.20260102030405+abcdef12")
        self.assertEqual(info.python_package_version, "1.2.3.dev20260102030405")
        self.assertEqual(info.config, "RelWithDebInfo")

    def test_records_source_commit_and_unique_build_id(self):
        first = build_info.create_build_info("dev", "Release", plugin_ep_root=self.root)
        second = build_info.create_build_info("dev", "Release", plugin_ep_root=self.root)
        self.assertEqual(first.source_commit, COMMIT)
        self.assertNotEqual(first.build_id, second.build_id)

    def test_release_version_is_the_base_version_and_requires_release_config(self):
        info = build_info.create_build_info("release", "Release", plugin_ep_root=self.root)
        self.assertEqual((info.package_version, info.python_package_version), ("1.2.3", "1.2.3"))
        with self.assertRaisesRegex(build_info.PackagingError, "requires the Release config"):
            build_info.create_build_info("release", "Debug", plugin_ep_root=self.root)

    def test_rejects_invalid_base_version(self):
        (self.root / "VERSION_NUMBER").write_text("1.2\n", encoding="utf-8")
        with self.assertRaisesRegex(build_info.PackagingError, "not valid SemVer"):
            build_info.create_build_info("release", "Release", plugin_ep_root=self.root)

    def test_filename_version(self):
        self.assertEqual(build_info.filename_version(DEV_INFO.package_version), "1.2.3.dev.20260102030405.abcdef12")
        self.assertEqual(build_info.filename_version("1.2.3"), "1.2.3")


class PlatformTest(unittest.TestCase):
    def test_host_platform(self):
        cases = [
            ("Windows", "AMD64", "win-x64"),
            ("Windows", "ARM64", "win-arm64"),
            ("Linux", "x86_64", "linux-x64"),
            ("Linux", "aarch64", "linux-arm64"),
            ("Darwin", "arm64", "macos-arm64"),
        ]
        for system, machine, expected in cases:
            with (
                self.subTest(system=system, machine=machine),
                unittest.mock.patch.object(build_info.platform, "system", return_value=system),
                unittest.mock.patch.object(build_info.platform, "machine", return_value=machine),
            ):
                self.assertEqual(build_info.get_host_platform(), expected)

        with (
            unittest.mock.patch.object(build_info.platform, "system", return_value="Darwin"),
            unittest.mock.patch.object(build_info.platform, "machine", return_value="x86_64"),
            self.assertRaisesRegex(build_info.PackagingError, "Unsupported host platform"),
        ):
            build_info.get_host_platform()

    def test_parse_platforms(self):
        self.assertEqual(build_info.parse_platforms(" win-x64, linux-x64,win-x64 "), ["win-x64", "linux-x64"])
        for value in ("", "win-x86"):
            with self.subTest(value=value), self.assertRaises(build_info.PackagingError):
                build_info.parse_platforms(value)


class BuildInfoFileTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

    def write_artifact(self, name, info):
        build_info.write_build_info(info, self.root / name / build_info.BUILD_INFO_FILENAME)

    def test_round_trip_with_and_without_platform(self):
        for info in (DEV_INFO, DEV_INFO.with_platform("linux-arm64")):
            with self.subTest(platform=info.platform):
                path = self.root / build_info.BUILD_INFO_FILENAME
                build_info.write_build_info(info, path)
                self.assertEqual(build_info.read_build_info(path), info)
                self.assertEqual("platform" in json.loads(path.read_text(encoding="utf-8")), info.platform is not None)

    def test_rejects_invalid_content(self):
        path = self.root / build_info.BUILD_INFO_FILENAME
        valid = dataclasses.asdict(DEV_INFO.with_platform("linux-x64"))
        for content, message in (
            ("not json", "not valid JSON"),
            (json.dumps([valid]), "does not contain a JSON object"),
            (json.dumps({**valid, "build_id": None}), "invalid 'build_id'"),
            (json.dumps({**valid, "config": 1}), "invalid 'config'"),
            (json.dumps({**valid, "platform": "win-x86"}), "unsupported platform"),
        ):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(build_info.PackagingError, message):
                    build_info.read_build_info(path)

    def test_selects_requested_platforms_in_order(self):
        self.write_artifact("a", DEV_INFO.with_platform("linux-x64"))
        self.write_artifact("b", DEV_INFO.with_platform("win-x64"))
        self.write_artifact("run", DEV_INFO)
        info, artifacts = build_info.select_platform_artifacts(self.root, ["win-x64", "linux-x64"])
        self.assertEqual(info, DEV_INFO)
        self.assertEqual(artifacts, {"win-x64": self.root / "b", "linux-x64": self.root / "a"})

    def test_rejects_missing_platform(self):
        self.write_artifact("a", DEV_INFO.with_platform("linux-x64"))
        with self.assertRaisesRegex(build_info.PackagingError, "Missing platform artifact.*win-x64"):
            build_info.select_platform_artifacts(self.root, ["linux-x64", "win-x64"])

    def test_rejects_same_version_artifacts_from_different_runs(self):
        for other in (
            dataclasses.replace(DEV_INFO, build_id="build-2"),
            dataclasses.replace(DEV_INFO, source_commit="1" * 40),
        ):
            with self.subTest(other=other), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                build_info.write_build_info(DEV_INFO.with_platform("linux-x64"), root / "a" / "build_info.json")
                build_info.write_build_info(other.with_platform("win-x64"), root / "b" / "build_info.json")
                with self.assertRaisesRegex(build_info.PackagingError, "not from the same packaging run"):
                    build_info.select_platform_artifacts(root, ["linux-x64", "win-x64"])

    def test_rejects_duplicate_platform_artifacts(self):
        self.write_artifact("a", DEV_INFO.with_platform("linux-x64"))
        self.write_artifact("c", DEV_INFO.with_platform("linux-x64"))
        with self.assertRaisesRegex(build_info.PackagingError, "more than one artifact for platform linux-x64"):
            build_info.select_platform_artifacts(self.root, ["linux-x64"])


if __name__ == "__main__":
    unittest.main()
