# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Keep physical storage bindings private to the C++ WebGPU shader helpers."""

import re
import unittest
from pathlib import Path


def _cpp_string_literals(text):
    # C++ storage_name/storage_offset identifiers are not shader binding names.
    tokens = re.compile(
        r"//[^\n]*|/\*.*?\*/|\'(?:\\.|[^\'\\])*\'|"
        r'R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\((?P<raw>.*?)\)(?P=delimiter)"|'
        r'"(?P<quoted>(?:\\.|[^"\\])*)"',
        re.DOTALL,
    )
    return "\n".join(
        match["raw"] if match["raw"] is not None else match["quoted"]
        for match in tokens.finditer(text)
        if match["raw"] is not None or match["quoted"] is not None
    )


# These non-binding identifiers happen to share the `storage_` prefix: an ONNX
# attribute name in pool.cc and the local variable generated in shader_variable.cc.
_ALLOWED_NON_BINDING_NAMES = {
    "onnxruntime/core/providers/webgpu/nn/pool.cc": {"storage_order"},
    "onnxruntime/core/providers/webgpu/shader_variable.cc": {"storage_offset"},
}


class StorageAccessPolicyTest(unittest.TestCase):
    def test_cpp_scan_distinguishes_host_names_from_shader_strings(self):
        source = """
            auto storage_offset = 0;  // "storage_comment"
            /* R"(storage_comment)" */
            auto code = "storage_input[i]";
            auto raw = R"wgsl(storage_output[i] = storage_input[i];)wgsl";
            auto prefix = "storage_" + name;
        """
        self.assertEqual(
            _cpp_string_literals(source),
            "storage_input[i]\nstorage_output[i] = storage_input[i];\nstorage_",
        )

    def test_operators_do_not_bypass_storage_helpers(self):
        root = Path(__file__).resolve().parents[4]
        providers = (root / "onnxruntime/core/providers/webgpu", root / "onnxruntime/contrib_ops/webgpu")
        binding_owner = providers[0] / "shader_helper.cc"
        storage_name = re.compile(r"\bstorage_\w*")
        storage_declaration = re.compile(r"\bvar\s*<\s*storage\b")
        checked = 0
        for provider in providers:
            self.assertTrue(provider.is_dir(), str(provider))
            for source in sorted(provider.rglob("*")):
                if not source.is_file() or not source.name.endswith(
                    (".cc", ".cpp", ".h", ".hpp", ".wgsl", ".wgsl.template")
                ):
                    continue
                if source == binding_owner or "node_modules" in source.parts:
                    continue
                checked += 1
                relative = source.relative_to(root).as_posix()
                with self.subTest(source=relative):
                    text = source.read_text(encoding="utf-8")
                    if source.suffix in (".cc", ".cpp", ".h", ".hpp"):
                        text = _cpp_string_literals(text)
                    self.assertIsNone(
                        storage_declaration.search(text), "Only ShaderHelper may declare storage bindings"
                    )
                    allowed = _ALLOWED_NON_BINDING_NAMES.get(relative, set())
                    disallowed = sorted(set(storage_name.findall(text)) - allowed)
                    self.assertEqual(
                        disallowed,
                        [],
                        "Physical binding names are private; use ShaderVariableHelper.",
                    )
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
