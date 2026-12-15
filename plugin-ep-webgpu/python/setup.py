# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Minimal setup.py to produce a platform-specific wheel.

The package contains pre-built native libraries (not CPython extension modules),
so the wheel tag should be py3-none-{platform} rather than cp3XX-cp3XX-{platform}.
This means a single wheel works across all supported Python versions.
"""

import platform
import re
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.dist import Distribution


def _macos_platform_tag_for_machine(plat: str, machine: str) -> str:
    """Return a macOS platform tag with its architecture replaced by `machine`.

    setuptools takes the architecture from the Python interpreter, which can be "universal2" even though the packaged
    library is built only for the host architecture. The minimum macOS version in `plat` comes from the packaged
    binaries and is kept.
    """
    match = re.fullmatch(r"(macosx_\d+_\d+)_[a-z][a-z0-9_]*", plat)
    if match is None:
        raise ValueError(f"Unexpected macOS platform tag: {plat}")
    return f"{match.group(1)}_{machine}"


class PlatformBdistWheel(bdist_wheel):
    """Override wheel tags to py3-none-{platform}."""

    def get_tag(self):
        _, _, plat = super().get_tag()
        # An explicitly given platform name (e.g. for binaries built for another platform) is used as is.
        if sys.platform == "darwin" and not self.plat_name_supplied:
            plat = _macos_platform_tag_for_machine(plat, platform.machine())
        return "py3", "none", plat


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


if __name__ == "__main__":
    setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": PlatformBdistWheel})
