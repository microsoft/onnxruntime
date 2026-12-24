# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def find_cpp_compiler() -> str | None:
    if sys.platform != "win32":
        return shutil.which("clang++") or shutil.which("g++") or shutil.which("cl")

    if compiler := shutil.which("cl"):
        return compiler

    # A Clang installation can be on PATH even if it cannot use the installed MSVC STL.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "probe.cc"
        source.write_text("#include <string>\nint main() { return std::string{}.size(); }\n", encoding="utf-8")
        for name in ("clang++", "g++"):
            if compiler := shutil.which(name):
                result = subprocess.run(
                    [compiler, "-std=c++20", str(source), "-o", str(root / "probe.exe")],
                    cwd=root,
                    capture_output=True,
                    check=False,
                )
                if result.returncode == 0:
                    return compiler
    return None
