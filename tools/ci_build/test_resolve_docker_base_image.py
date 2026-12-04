# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import resolve_docker_base_image as resolver


class RegistrySelectionTest(unittest.TestCase):
    def setUp(self):
        self.manifest = resolver.load_manifest()

    def test_registry_selection(self):
        family = "cuda13_x64_almalinux8_gcc14"
        digest = self.manifest["images"][family]["digest"]
        ghcr, acr = (self.manifest["registries"][name] for name in ("ghcr", "acr"))
        self.assertEqual(resolver.resolve_family(family), f"{ghcr}/{family}@{digest}")
        self.assertEqual(resolver.resolve_family(family, registry="acr"), f"{acr}/{family}@{digest}")
        with self.assertRaisesRegex(ValueError, "Unknown Docker base-image registry"):
            resolver.resolve_family(family, registry="missing")

        dockerfile = resolver.DOCKER_DIR / "Dockerfile.manylinux2_28_cpu"
        arguments = resolver.resolve_build_args(str(dockerfile), registry="acr")
        self.assertEqual(arguments[0], "--build-arg")
        self.assertTrue(arguments[1].startswith(f"BASEIMAGE={acr}/cpu_x64_almalinux8_gcc14@sha256:"))


if __name__ == "__main__":
    unittest.main()
