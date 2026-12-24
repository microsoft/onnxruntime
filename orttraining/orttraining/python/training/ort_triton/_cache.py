# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

# from torch/_inductor/codecache.py
import base64
import hashlib
import os
import sys
import tempfile
import threading
from types import ModuleType


def _code_hash(code):
    return "c" + base64.b32encode(hashlib.sha256(code.encode("utf-8")).digest())[:51].decode("utf-8").lower()


def _write_atomic(path: str, source_code: str):
    # use a temp file for thread safety
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(source_code)
    os.replace(tmp_path, path)


class PyCodeCache:
    cache = {}  # noqa: RUF012
    clear = staticmethod(cache.clear)
    _cache_dir: tempfile.TemporaryDirectory[str] | None = None
    _cache_dir_lock = threading.Lock()

    @classmethod
    def load(cls, source_code: str) -> ModuleType:
        key = _code_hash(source_code)
        if key not in cls.cache:
            with cls._cache_dir_lock:
                if cls._cache_dir is None:
                    cls._cache_dir = tempfile.TemporaryDirectory(prefix="ort_triton_")
                subdir = os.path.join(cls._cache_dir.name, key[1:3])
            os.makedirs(subdir, mode=0o700, exist_ok=True)
            path = os.path.join(subdir, f"{key}.py")
            # Triton needs the file for source inspection, but execute only the generated source.
            _write_atomic(path, source_code)
            code = compile(source_code, path, "exec")
            mod = ModuleType(f"{__name__}.{key}")
            mod.__file__ = path
            mod.key = key
            exec(code, mod.__dict__, mod.__dict__)
            sys.modules[mod.__name__] = mod
            # another thread might set this first
            cls.cache.setdefault(key, mod)
        return cls.cache[key]


class ModuleCache:
    cache = {}  # noqa: RUF012
    clear = staticmethod(cache.clear)

    @classmethod
    def load(cls, key_func, mod_func, *args) -> tuple[str, ModuleType]:
        key = key_func(*args)
        if key not in cls.cache:
            func_name, mod = mod_func(*args)
            cls.cache[key] = (func_name, mod)
        return cls.cache[key]
