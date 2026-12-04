# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import resolve_docker_base_image as resolver

GHCR_PREFIX = "ghcr.io/microsoft/onnxruntime/base/"
ACR_PREFIX = "onnxruntimebuildcache.azurecr.io/internal/azureml/onnxruntime/build/"


class ManifestParityTest(unittest.TestCase):
    def setUp(self):
        self.github = resolver.load_manifest(resolver.MANIFEST_PATH)
        self.azure_pipelines = resolver.load_manifest(resolver.AZURE_PIPELINES_MANIFEST_PATH)

    def test_manifests_differ_only_by_registry(self):
        for family, image in self.github["images"].items():
            self.assertEqual(image["repository"], GHCR_PREFIX + family)
        for family, image in self.azure_pipelines["images"].items():
            self.assertEqual(image["repository"], ACR_PREFIX + family)

        normalized = copy.deepcopy(self.azure_pipelines)
        for image in normalized["images"].values():
            image["repository"] = image["repository"].replace(ACR_PREFIX, GHCR_PREFIX, 1)
        self.assertEqual(normalized, self.github)

    def test_manifest_selection(self):
        family = "cuda13_x64_almalinux8_gcc14"
        digest = self.github["images"][family]["digest"]
        self.assertEqual(resolver.resolve_family(family), f"{GHCR_PREFIX}{family}@{digest}")
        self.assertEqual(
            resolver.resolve_family(family, manifest_path=resolver.AZURE_PIPELINES_MANIFEST_PATH),
            f"{ACR_PREFIX}{family}@{digest}",
        )

        dockerfile = resolver.DOCKER_DIR / "Dockerfile.manylinux2_28_cpu"
        arguments = resolver.resolve_build_args(str(dockerfile), manifest_path=resolver.AZURE_PIPELINES_MANIFEST_PATH)
        self.assertEqual(arguments[0], "--build-arg")
        self.assertTrue(arguments[1].startswith(f"BASEIMAGE={ACR_PREFIX}cpu_x64_almalinux8_gcc14@sha256:"))


if __name__ == "__main__":
    unittest.main()
