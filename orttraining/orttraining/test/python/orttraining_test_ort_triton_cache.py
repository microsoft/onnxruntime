# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import inspect
import os
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import ExitStack
from pathlib import Path

_TEST_DIR = Path(__file__).resolve().parent
_CACHE_PATH = _TEST_DIR / "onnxruntime" / "training" / "ort_triton" / "_cache.py"
if not _CACHE_PATH.is_file():
    _CACHE_PATH = _TEST_DIR.parent.parent / "python" / "training" / "ort_triton" / "_cache.py"

_SOURCE = "def kernel():\n    return 42\n"


class TestPyCodeCache(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        temp_dir = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(unittest.mock.patch.object(tempfile, "tempdir", temp_dir))

    def _load_cache(self, name):
        # Import the standalone cache without requiring the training extension or Triton.
        spec = importlib.util.spec_from_file_location(name, _CACHE_PATH)
        assert spec is not None and spec.loader is not None
        cache = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cache)
        self.addCleanup(self._cleanup_cache, cache.PyCodeCache)
        return cache

    @staticmethod
    def _cleanup_cache(cache):
        for module in cache.cache.values():
            sys.modules.pop(module.__name__, None)
        if cache._cache_dir is not None:
            cache._cache_dir.cleanup()

    def test_load_uses_generated_source_and_preserves_introspection(self):
        cache = self._load_cache("ort_triton_cache_test")
        with unittest.mock.patch.object(
            cache, "open", create=True, side_effect=AssertionError("cache source was reopened")
        ):
            module = cache.PyCodeCache.load(_SOURCE)
            self.assertIs(cache.PyCodeCache.load(_SOURCE), module)

        self.assertEqual(module.kernel(), 42)
        self.assertEqual(inspect.getsource(module.kernel), _SOURCE)

    def test_independent_caches_use_private_directories(self):
        first_cache = self._load_cache("ort_triton_cache_first")
        second_cache = self._load_cache("ort_triton_cache_second")
        first_path = Path(inspect.getfile(first_cache.PyCodeCache.load(_SOURCE)))
        second_path = Path(inspect.getfile(second_cache.PyCodeCache.load(_SOURCE)))
        self.assertNotEqual(first_path.parents[1], second_path.parents[1])

        if os.name == "posix":
            for path in (first_path, first_path.parent, first_path.parents[1]):
                self.assertEqual(path.stat().st_mode & 0o077, 0, str(path))
