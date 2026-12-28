# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Execute the real FlashAttention template's C++ shader generator."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR.parent.parent))

from wgsl_template.code_generator import resolve_code_generator  # noqa: E402
from wgsl_template.generator import generate  # noqa: E402
from wgsl_template.loader import load_from_directory  # noqa: E402
from wgsl_template.parser import parse  # noqa: E402
from wgsl_template.test.cpp_compiler import find_cpp_compiler  # noqa: E402

_SOURCE_ROOT = _THIS_DIR.parents[3] / "onnxruntime" / "contrib_ops" / "webgpu"
_COMPILER = find_cpp_compiler()


class FlashAttentionTemplateTest(unittest.TestCase):
    @unittest.skipUnless(_COMPILER, "C++ compiler unavailable")
    def test_reduction_expansion_and_fallbacks(self) -> None:
        repo = parse(load_from_directory(_SOURCE_ROOT))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("static-cpp", "static-cpp-literal"):
                cg = resolve_code_generator(mode)
                result = generate("bert/flash_attention.wgsl.template", repo, cg)
                strings = "\n".join(
                    f"const char* __str_{index} = {json.dumps(value)};"
                    for value, index in (cg.string_table or {}).items()
                )
                params = "\n".join(f"int __param_{name} = 0;" for name in result.params)
                variables = "\n".join(
                    f'StubVar __var_storage_{name}{{"{name}"}}; auto* __var_{name} = &__var_storage_{name};'
                    for name in result.variables
                )
                source = (
                    """#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#define ORT_RETURN_IF_NOT(cond, message) if (!(cond)) return 1;
#define MainFunctionStart() { ss << "// MAIN\\n";
#define MainFunctionEnd() }
namespace absl {
template <typename... T>
std::string StrCat(T&&... values) {
  std::ostringstream ss;
  (ss << ... << std::forward<T>(values));
  return ss.str();
}
}  // namespace absl
struct StubVar {
  const char* name;
  std::string GetByOffset(const std::string& offset) const { return std::string(name) + "[" + offset + "]"; }
  std::string SetByOffset(const std::string& offset, const std::string& value) const {
    return std::string(name) + "[" + offset + "] = " + value + ";";
  }
};
int main(int argc, char** argv) {
  if (argc != 6) return 2;
  std::ostringstream ss;
"""
                    + params
                    + "\n"
                    + variables
                    + "\n"
                    + strings
                    + """
  __param_qkv_head_size = std::atoi(argv[1]);
  __param_head_size_vec_param = __param_qkv_head_size / 4;
  __param_use_shm_path = std::atoi(argv[2]);
  __param_unroll_shm_inner = std::atoi(argv[3]);
  __param_max_k_step_param = std::atoi(argv[4]);
  __param_defer_shm_norm = std::atoi(argv[5]);
  __param_qkv_num_heads = 2;
"""
                    + result.code
                    + """
  std::cout << ss.str();
  return 0;
}
"""
                )
                cpp = root / "flash.cc"
                exe = root / "flash.exe"
                cpp.write_text(source, encoding="utf-8")
                command = (
                    [_COMPILER, "/nologo", "/EHsc", "/std:c++17", str(cpp), f"/Fe:{exe}"]
                    if Path(_COMPILER).stem.lower() == "cl"
                    else [_COMPILER, "-std=c++17", str(cpp), "-o", str(exe)]
                )
                compiled = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
                self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                for head_size in (64, 128, 192, 256, 512):
                    for use_shm, is_nvidia in ((True, True), (True, False), (False, True)):
                        for max_k_step in (16, 32):
                            expand = is_nvidia and use_shm and head_size // 4 <= 32
                            for defer_norm in (False, True) if expand else (False,):
                                with self.subTest(
                                    mode=mode,
                                    head_size=head_size,
                                    shm=use_shm,
                                    nvidia=is_nvidia,
                                    max_k_step=max_k_step,
                                    defer_norm=defer_norm,
                                ):
                                    shader = subprocess.run(
                                        [
                                            str(exe),
                                            str(head_size),
                                            str(int(use_shm)),
                                            str(int(expand)),
                                            str(max_k_step),
                                            str(int(defer_norm)),
                                        ],
                                        check=True,
                                        capture_output=True,
                                        text=True,
                                    ).stdout
                                    self.assertIn("alias qk_precision = f32;", shader)
                                    self.assertNotRegex(shader, r"\bloop\s*\(")
                                    self.assertNotIn("flash_qk_unrolled", shader)
                                    self.assertNotIn("flash_pv_unrolled", shader)
                                    self.assertNotIn("flash_loadq_unrolled", shader)
                                    self.assertNotIn("flash_writeo_unrolled", shader)
                                    if use_shm:
                                        self.assertIn(
                                            "fn writeo(batch_idx : u32, o_idx_global : u32, head_idx : u32, inv_denom : q_element_t) {",
                                            shader,
                                        )
                                        self.assertIn("writeo(batch_idx, q_idx_global, head_idx, inv_denom);", shader)
                                    else:
                                        self.assertIn(
                                            "fn writeo(batch_idx : u32, o_idx_global : u32, head_idx : u32) {",
                                            shader,
                                        )
                                        self.assertIn("writeo(batch_idx, q_idx_global, head_idx);", shader)
                                    if not expand:
                                        if use_shm:
                                            self.assertIn("for (var i = 0u; i < head_size_vec; i++)", shader)
                                            self.assertIn("for (var k = 0u; k < max_k_step; k++)", shader)
                                        continue
                                    main = shader.split("// MAIN\n", 1)[1]
                                    qk_statements = re.findall(
                                        r"qk_scores\[\((\d+)\)\] \+= dot\(qi, vec4<qk_precision>\(k_tile\[\((\d+)\)\]\[\((\d+)\)\]\)\);",
                                        main,
                                    )
                                    self.assertEqual(
                                        qk_statements,
                                        [
                                            (str(k), str(k), str(i))
                                            for i in range(head_size // 4)
                                            for k in range(max_k_step)
                                        ],
                                    )
                                    pv_statements = re.findall(
                                        r"acc = fma\(v_tile\[\((\d+)\)\]\[\((\d+)\)\], q_value_t\(q_element_t\(qk_scores\[\((\d+)\)\]\)\), acc\);",
                                        main,
                                    )
                                    self.assertEqual(
                                        pv_statements,
                                        [
                                            (str(k), str(i), str(k))
                                            for i in range(head_size // 4)
                                            for k in range(max_k_step)
                                        ],
                                    )
                                    if defer_norm:
                                        self.assertIn("let o_ratio = exp_scale;", main)
                                        self.assertIn("* inv_denom;", shader)
                                    else:
                                        self.assertIn("let o_ratio = dleft * inv_d;", main)
                                        self.assertIn("vec4<qk_precision>(o_ratio), vec4<qk_precision>(acc)", main)
