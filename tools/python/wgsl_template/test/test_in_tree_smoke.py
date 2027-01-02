# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Snapshot-free smoke, equivalence, and syntax-check tests for in-tree WGSL templates.

Unlike fixture tests under ``testcases/`` (which pin generator golden output
against small, self-contained templates), this suite validates the real
``.wgsl.template`` files shipped under ``onnxruntime/core/providers/webgpu``
and ``onnxruntime/contrib_ops/webgpu`` without committing generated snapshots:

1. Both ``static-cpp`` and ``static-cpp-literal`` parse and generate every
   in-tree template cleanly with no template-key or filename collisions.
2. Output artifacts are complete and idempotent: ``index.h``, ``index_impl.h``
   (plus ``string_table.h`` for ``static-cpp``), and one ``generated/*.h`` per
   discovered template exist, and a second ``build()`` over the same directory
   leaves both the file set and backdated file mtimes unchanged.
3. The two backends are semantically equivalent: ``string_table.h`` has unique,
   non-orphan ``__str_N`` entries matching every reference in non-comment C++
   code, ``index.h`` matches identically, ``index_impl.h`` matches in exact
   order with verified per-file SHA-256 comments (modulo the single
   ``string_table.h`` include), and resolving ``__str_N`` via
   :func:`golden_compare.canonicalize` leaves no unresolved ``__str_N``
   identifiers and matches ``static-cpp-literal`` across every ``generated/*.h``.
4. When a C++20 compiler is available, the generated ``index.h`` and
   ``index_impl.h`` pass a lightweight syntax/type check against mock
   ``ShaderHelper`` / ``ShaderVariableHelper`` stubs, and the compiler's
   actual included-file list (MSVC ``/sourceDependencies``, GCC/Clang ``-H``)
   must match the exact generated file set.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from wgsl_template import build  # noqa: E402
from wgsl_template.test.cpp_compiler import find_cpp_compiler  # noqa: E402
from wgsl_template.test.golden_compare import canonicalize, read_tree  # noqa: E402

# Repo root: tools/python/wgsl_template/test/ -> ../../../..
_REPO_ROOT = _THIS_DIR.parents[3]
_SOURCE_DIRS = (
    _REPO_ROOT / "onnxruntime" / "core" / "providers" / "webgpu",
    _REPO_ROOT / "onnxruntime" / "contrib_ops" / "webgpu",
)
_TEMPLATE_EXT = ".wgsl.template"
_INCLUDE_PREFIX = "wgsl_template_gen/"
_DANGLING_STR_RE = re.compile(r"\b__str_(\d+)\b")
_CPP_COMMENT_OR_STRING_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'")
_STR_TABLE_DEF_RE = re.compile(r"^constexpr const char\* __str_(\d+) = .*;$", re.MULTILINE)
_INCLUDE_WITH_SHA256_RE = re.compile(r'^(#include "([^"]+)")  // ([0-9a-f]{64})$')
_GCC_INCLUDE_LINE_RE = re.compile(r"^\.+\s+(.+)$")
_BACKDATE_NS = 10_000_000_000  # 10s shift so spurious rewrites cannot hide in coarse mtime ticks.
_SYNTAX_CHECK_TIMEOUT_SECS = 120

# Minimal C++20 translation unit mirroring core/providers/webgpu/wgsl_templates/
# wgsl_gen.h + wgsl_gen.cc with type-checked stubs for ShaderHelper,
# FastOStringStream, ShaderVariableHelper, and absl::StrCat. Used with
# -fsyntax-only / /Zs to catch malformed C++ or invalid argument types
# generated for any in-tree template.
_SYNTAX_CHECK_HARNESS = r"""#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#define ORT_RETURN_IF_NOT(cond, ...) \
  do {                               \
    if (!(cond)) {                   \
      return Status::Error();        \
    }                                \
  } while (false)

namespace absl {
template <typename T>
concept AlphaNumArg =
    std::is_arithmetic_v<std::remove_cvref_t<T>> ||
    std::is_convertible_v<T, std::string_view>;

template <AlphaNumArg... Args>
std::string StrCat(Args&&...) {
  return {};
}
}  // namespace absl

namespace onnxruntime {
namespace common {
struct Status {
  static Status OK() { return {}; }
  static Status Error() { return {}; }
};
}  // namespace common

namespace webgpu {
using common::Status;

// Mirrors detail::FastOStringStream in core/providers/webgpu/string_utils.h,
// intentionally omitting operator<<(const void*) so stray pointers fail syntax check.
class StubOStringStream {
 public:
  StubOStringStream& operator<<(const char*) { return *this; }
  StubOStringStream& operator<<(const std::string&) { return *this; }
  StubOStringStream& operator<<(std::string_view) { return *this; }
  StubOStringStream& operator<<(char) { return *this; }
  StubOStringStream& operator<<(bool) = delete;
  template <typename T>
    requires(std::is_integral_v<T> && !std::is_same_v<T, char>)
  StubOStringStream& operator<<(T) { return *this; }
  template <typename T>
    requires std::is_floating_point_v<T>
  StubOStringStream& operator<<(T) { return *this; }
};

template <typename T>
concept StringOrIntegralArg =
    std::is_integral_v<std::remove_cvref_t<T>> ||
    std::is_convertible_v<T, std::string_view>;

template <StringOrIntegralArg TIdx, typename TRank>
  requires(std::is_same_v<TRank, int> || std::is_same_v<TRank, size_t>)
std::string GetElementAt(std::string_view, const TIdx&, TRank, bool = false) {
  return {};
}

class ShaderIndicesHelper {
 public:
  int NumComponents() const { return 1; }
  int Rank() const { return 1; }
  std::string OffsetToIndices(std::string_view) const { return {}; }
  std::string IndicesToOffset(std::string_view) const { return {}; }
  template <StringOrIntegralArg TIdx, StringOrIntegralArg TVal>
  std::string IndicesSet(std::string_view, const TIdx&, const TVal&) const { return {}; }
  template <StringOrIntegralArg TIdx>
  std::string IndicesGet(std::string_view, const TIdx&) const { return {}; }
};

class ShaderVariableHelper : public ShaderIndicesHelper {
 public:
  template <StringOrIntegralArg... TArgs>
  std::string Set(TArgs&&...) const { return {}; }
  std::string SetByIndices(std::string_view, std::string_view) const { return {}; }
  template <StringOrIntegralArg TOffset, StringOrIntegralArg TValue>
  std::string SetByOffset(TOffset&&, TValue&&, bool = false) const { return {}; }
  template <StringOrIntegralArg... TArgs>
  std::string Get(TArgs&&...) const { return {}; }
  std::string GetByIndices(std::string_view) const { return {}; }
  template <StringOrIntegralArg TOffset>
  std::string GetByOffset(TOffset&&, bool = false) const { return {}; }
  std::string AtomicPointer(std::string_view) const { return {}; }
  std::string SubgroupMatrixLoad(std::string_view, std::string_view,
                                 std::string_view, std::string_view) const { return {}; }
  std::string SubgroupMatrixLoad(std::string_view, std::string_view,
                                 std::string_view, std::string_view, std::string_view,
                                 std::string_view, std::string_view) const { return {}; }
  std::string SubgroupMatrixStore(std::string_view, std::string_view,
                                  std::string_view, std::string_view) const { return {}; }
};

class ShaderHelper {
 public:
  StubOStringStream& AdditionalImplementation() { return additional_ss_; }
  StubOStringStream& MainFunctionBody() { return body_ss_; }
  std::string GuardAgainstOutOfBoundsWorkgroupSizes(std::string_view) const { return {}; }

 private:
  StubOStringStream additional_ss_;
  StubOStringStream body_ss_;
};

namespace wgsl_gen {

template <size_t N>
struct string_template_filepath {
  std::array<char, N> data{};
  consteval string_template_filepath(const char (&str)[N + 1]) {
    for (size_t i = 0; i < N; ++i) {
      data[i] = str[i];
    }
  }
  consteval bool operator==(const string_template_filepath& other) const {
    return data == other.data;
  }
};

template <size_t StrLenWithNull>
string_template_filepath(const char (&str)[StrLenWithNull]) -> string_template_filepath<StrLenWithNull - 1>;

template <string_template_filepath TemplateName>
struct TemplateParameter;

template <string_template_filepath TemplateName,
          typename TemplateParameterType = typename TemplateParameter<TemplateName>::type>
Status ApplyTemplate(ShaderHelper& shader_helper, TemplateParameterType parameter);

#define INCLUDED_BY_WGSL_GEN_HEADER
#include "wgsl_template_gen/index.h"
#undef INCLUDED_BY_WGSL_GEN_HEADER

#define INCLUDED_BY_WGSL_GEN_IMPL
#include "wgsl_template_gen/index_impl.h"
#undef INCLUDED_BY_WGSL_GEN_IMPL

}  // namespace wgsl_gen
}  // namespace webgpu
}  // namespace onnxruntime
"""


def _discover_templates_in_dir(source_dir: Path) -> list[str]:
    """Return sorted relative POSIX paths for real template files under ``source_dir``,
    matching :mod:`wgsl_template.loader` (skipping symlinks and escaping paths)."""
    base = source_dir.resolve()
    templates: list[str] = []

    def _scan(current: Path) -> None:
        for entry in sorted(os.listdir(current)):
            full = current / entry
            try:
                resolved = full.resolve()
                resolved.relative_to(base)
            except (OSError, ValueError):
                continue
            if full.is_symlink():
                continue
            if full.is_dir():
                _scan(full)
            elif full.is_file() and entry.endswith(_TEMPLATE_EXT):
                templates.append(full.relative_to(base).as_posix())

    _scan(base)
    return sorted(templates)


def _mtimes_ns(root: Path) -> dict[str, int]:
    """Map every relative POSIX file path under ``root`` to its mtime_ns."""
    mtimes: dict[str, int] = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            full = Path(dirpath) / name
            mtimes[full.relative_to(root).as_posix()] = full.stat().st_mtime_ns
    return mtimes


def _backdate_tree(root: Path) -> None:
    """Shift every file's atime/mtime backward so any rewrite visibly changes mtime_ns."""
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            full = Path(dirpath) / name
            st = full.stat()
            os.utime(full, ns=(max(0, st.st_atime_ns - _BACKDATE_NS), max(0, st.st_mtime_ns - _BACKDATE_NS)))


def _strip_cpp_comments_and_strings(text: str) -> str:
    """Remove C++ comments (including ``// N | ...`` source-reference lines) and
    string/character literals so identifier scans only inspect generated C++ code."""
    return _CPP_COMMENT_OR_STRING_RE.sub(" ", text)


def _filter_included_paths(raw_paths: list[str], include_root: Path, out_dir: Path) -> set[str]:
    """Resolve ``raw_paths`` (relative to ``include_root`` if not absolute) and
    return the relative POSIX paths that live under ``out_dir``."""
    resolved_root = include_root.resolve()
    resolved_out = out_dir.resolve()
    included: set[str] = set()
    for raw_path in raw_paths:
        stripped = raw_path.strip()
        if not stripped:
            continue
        candidate = Path(stripped)
        if not candidate.is_absolute():
            candidate = resolved_root / candidate
        try:
            rel = candidate.resolve(strict=False).relative_to(resolved_out)
        except (OSError, ValueError):
            continue
        included.add(rel.as_posix())
    return included


def _parse_msvc_source_dependencies(deps_json: str, include_root: Path, out_dir: Path) -> set[str]:
    """Extract relative POSIX paths under ``out_dir`` from MSVC
    ``/sourceDependencies`` UTF-8 JSON output."""
    payload = json.loads(deps_json)
    data = payload.get("Data") if isinstance(payload, dict) else None
    includes = data.get("Includes") if isinstance(data, dict) else None
    if not isinstance(includes, list) or not all(isinstance(p, str) for p in includes):
        raise AssertionError(f"Unexpected MSVC /sourceDependencies JSON structure: {payload!r}")
    return _filter_included_paths(includes, include_root, out_dir)


def _parse_gcc_included_files(output: str, include_root: Path, out_dir: Path) -> set[str]:
    """Extract relative POSIX paths under ``out_dir`` from GCC/Clang ``-H`` output."""
    raw_paths = [match.group(1) for line in output.splitlines() if (match := _GCC_INCLUDE_LINE_RE.match(line.rstrip()))]
    return _filter_included_paths(raw_paths, include_root, out_dir)


def _run_cpp_syntax_check(compiler: str, include_root: Path, out_dir: Path, extra_source: str = "") -> set[str]:
    """Run ``-fsyntax-only -H`` (GCC/Clang) or ``/Zs /sourceDependencies`` (MSVC)
    on ``_SYNTAX_CHECK_HARNESS`` and return the relative paths under ``out_dir``
    actually included by the preprocessor."""
    is_msvc = Path(compiler).stem.lower() == "cl"
    harness_cpp = include_root / "syntax_check.cc"
    harness_cpp.write_text(_SYNTAX_CHECK_HARNESS + extra_source, encoding="utf-8")
    deps_path = include_root / "syntax_check.deps.json"
    env = None

    if is_msvc:
        deps_path.unlink(missing_ok=True)
        # Use /sourceDependencies instead of /showIncludes because MSVC always writes
        # the JSON file in UTF-8 regardless of ConsoleOutputCP, ACP, VSLANG, or
        # VS_UNICODE_OUTPUT. Clear VS_UNICODE_OUTPUT so error diagnostics stay on stdout.
        env = {k: v for k, v in os.environ.items() if k.upper() != "VS_UNICODE_OUTPUT"}
        cmd = [
            compiler,
            "/nologo",
            "/utf-8",
            "/Zs",
            "/sourceDependencies",
            deps_path.name,
            "/std:c++20",
            "/I.",
            harness_cpp.name,
        ]
    else:
        cmd = [compiler, "-fsyntax-only", "-H", "-std=c++20", "-I.", harness_cpp.name]

    result = subprocess.run(
        cmd,
        cwd=include_root,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=_SYNTAX_CHECK_TIMEOUT_SECS,
    )
    if result.returncode != 0:
        raise AssertionError(f"Generated C++ failed syntax check:\n{result.stdout}\n{result.stderr}")

    if is_msvc:
        if not deps_path.is_file():
            raise AssertionError(f"MSVC did not produce /sourceDependencies output at {deps_path}")
        return _parse_msvc_source_dependencies(deps_path.read_text(encoding="utf-8-sig"), include_root, out_dir)
    return _parse_gcc_included_files(result.stderr, include_root, out_dir)


def _strip_validated_include_hashes(text: str, raw_tree: dict[str, str]) -> list[str]:
    """Validate that ``index_impl.h`` includes every non-index file in ``raw_tree``
    exactly once with a matching SHA-256 comment, and return lines with the hash
    comments stripped."""
    normalized: list[str] = []
    included_files: list[str] = []
    for line in text.split("\n"):
        if line.startswith("#include "):
            match = _INCLUDE_WITH_SHA256_RE.match(line)
            if match is None:
                raise AssertionError(f"Expected '#include \"...\"  // <sha256>' line, got: {line!r}")
            include_stmt, include_path, digest = match.groups()
            if not include_path.startswith(_INCLUDE_PREFIX):
                raise AssertionError(f"Include path {include_path!r} does not start with {_INCLUDE_PREFIX!r}")
            rel = include_path.removeprefix(_INCLUDE_PREFIX)
            if rel not in raw_tree:
                raise AssertionError(f"Included file {rel!r} missing from generated tree")
            expected_digest = hashlib.sha256(raw_tree[rel].encode("utf-8")).hexdigest()
            if digest != expected_digest:
                raise AssertionError(
                    f"SHA-256 mismatch for {rel!r} in index_impl.h: got {digest}, expected {expected_digest}"
                )
            included_files.append(rel)
            normalized.append(include_stmt)
        else:
            normalized.append(line)

    expected_includes = set(raw_tree.keys()) - {"index.h", "index_impl.h"}
    if len(included_files) != len(set(included_files)):
        raise AssertionError(f"Duplicate #include entries in index_impl.h: {included_files}")
    if set(included_files) != expected_includes:
        raise AssertionError(
            f"index_impl.h #include set mismatch: missing={sorted(expected_includes - set(included_files))}, "
            f"unexpected={sorted(set(included_files) - expected_includes)}"
        )
    return normalized


class InTreeTemplatesSmokeTest(unittest.TestCase):
    _temp_dir: Path
    _outputs: dict[str, Path]
    _trees: dict[str, dict[str, str]]
    _templates_by_dir: dict[Path, list[str]]
    _expected_templates: list[str]

    @classmethod
    def setUpClass(cls) -> None:
        for source_dir in _SOURCE_DIRS:
            if not source_dir.is_dir():
                raise AssertionError(f"Expected WebGPU source directory not found: {source_dir}")

        cls._templates_by_dir = {source_dir: _discover_templates_in_dir(source_dir) for source_dir in _SOURCE_DIRS}
        cls._expected_templates = sorted(rel for templates in cls._templates_by_dir.values() for rel in templates)
        cls._temp_dir = Path(tempfile.mkdtemp(prefix="wgsl_in_tree_smoke_"))
        cls._outputs = {}
        cls._trees = {}
        try:
            for generator in ("static-cpp", "static-cpp-literal"):
                include_root = cls._temp_dir / generator
                out_dir = include_root / _INCLUDE_PREFIX.rstrip("/")
                build(
                    source_dirs=_SOURCE_DIRS,
                    out_dir=out_dir,
                    generator=generator,
                    include_path_prefix=_INCLUDE_PREFIX,
                    preserve_code_reference=True,
                )
                cls._outputs[generator] = out_dir
                cls._trees[generator] = read_tree(out_dir)
        except Exception:
            shutil.rmtree(cls._temp_dir, ignore_errors=True)
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._temp_dir, ignore_errors=True)

    def test_discovers_core_and_contrib_templates_without_collisions(self) -> None:
        self.assertGreater(len(self._expected_templates), 0)
        self.assertEqual(
            len(self._expected_templates),
            len(set(self._expected_templates)),
            "Duplicate relative template key across core and contrib_ops source directories",
        )
        for source_dir, templates in self._templates_by_dir.items():
            self.assertGreater(len(templates), 0, f"No templates discovered under {source_dir}")

    def test_artifacts_complete_and_build_is_idempotent(self) -> None:
        expected_generated = {f"generated/{rel[: -len(_TEMPLATE_EXT)]}.h" for rel in self._expected_templates}

        for generator in ("static-cpp", "static-cpp-literal"):
            with self.subTest(generator=generator):
                out_dir = self._outputs[generator]
                tree = self._trees[generator]
                expected_files = {"index.h", "index_impl.h"} | expected_generated
                if generator == "static-cpp":
                    expected_files.add("string_table.h")

                self.assertEqual(set(tree.keys()), expected_files)
                for rel, text in tree.items():
                    self.assertTrue(text.strip(), f"{generator}: {rel} is unexpectedly empty")

                # Backdate mtimes before rebuilding so any spurious rewrite is observable
                # even on coarse-granularity filesystems.
                _backdate_tree(out_dir)
                mtimes_before = _mtimes_ns(out_dir)
                build(
                    source_dirs=_SOURCE_DIRS,
                    out_dir=out_dir,
                    generator=generator,
                    include_path_prefix=_INCLUDE_PREFIX,
                    preserve_code_reference=True,
                )
                self.assertEqual(mtimes_before, _mtimes_ns(out_dir))
                self.assertEqual(tree, read_tree(out_dir))

    def test_static_cpp_and_literal_are_semantically_equivalent(self) -> None:
        static_raw = self._trees["static-cpp"]
        literal_raw = self._trees["static-cpp-literal"]
        static_canon = canonicalize(static_raw)
        literal_canon = canonicalize(literal_raw)

        # Only static-cpp emits string_table.h.
        self.assertIn("string_table.h", static_raw)
        self.assertNotIn("string_table.h", literal_raw)
        self.assertEqual(set(static_raw.keys()) - {"string_table.h"}, set(literal_raw.keys()))

        # index.h has no __str_N tokens or hashes and must match identically in raw order.
        self.assertEqual(
            static_raw["index.h"],
            literal_raw["index.h"],
            "index.h: static-cpp differs from static-cpp-literal",
        )

        # Validate string_table.h definitions: unique IDs matching all references in generated C++ code
        # (ignoring // source-reference comments and quoted string literals).
        defined_ids = _STR_TABLE_DEF_RE.findall(static_raw["string_table.h"])
        self.assertGreater(len(defined_ids), 0, "static-cpp: string_table.h defines no strings")
        self.assertEqual(len(defined_ids), len(set(defined_ids)), "static-cpp: duplicate __str_N definitions")
        referenced_ids: set[str] = set()
        for rel, text in static_raw.items():
            if rel.startswith("generated/"):
                code_only = _strip_cpp_comments_and_strings(text)
                referenced_ids.update(m.group(1) for m in _DANGLING_STR_RE.finditer(code_only))
        self.assertEqual(set(defined_ids), referenced_ids, "static-cpp: string_table.h entries mismatch references")

        # No unresolved __str_N identifier may remain in non-comment C++ code after canonicalization.
        for rel, text in static_canon.items():
            if rel == "string_table.h":
                continue
            code_only = _strip_cpp_comments_and_strings(text)
            self.assertIsNone(
                _DANGLING_STR_RE.search(code_only),
                f"static-cpp: unresolved __str_N reference in {rel}",
            )

        # Every generated/*.h must match identically after canonicalization.
        for rel in sorted(literal_canon):
            if rel in ("index.h", "index_impl.h"):
                continue
            with self.subTest(file=rel):
                self.assertEqual(
                    static_canon[rel],
                    literal_canon[rel],
                    f"{rel}: static-cpp (canonicalized) differs from static-cpp-literal",
                )

        # Compare index_impl.h in raw order (not sorted) with verified SHA-256 comments:
        # static-cpp must include string_table.h exactly once, before the first generated header,
        # and match static-cpp-literal everywhere else.
        static_index_lines = _strip_validated_include_hashes(static_raw["index_impl.h"], static_raw)
        literal_index_lines = _strip_validated_include_hashes(literal_raw["index_impl.h"], literal_raw)
        string_table_include = f'#include "{_INCLUDE_PREFIX}string_table.h"'
        self.assertEqual(static_index_lines.count(string_table_include), 1)
        table_idx = static_index_lines.index(string_table_include)
        first_generated_idx = next(
            i for i, line in enumerate(static_index_lines) if line.startswith(f'#include "{_INCLUDE_PREFIX}generated/')
        )
        self.assertLess(
            table_idx,
            first_generated_idx,
            "static-cpp: string_table.h must be included before generated template headers",
        )
        static_without_table = static_index_lines[:table_idx] + static_index_lines[table_idx + 1 :]
        self.assertEqual(static_without_table, literal_index_lines)

    def test_generated_headers_pass_cpp_syntax_check(self) -> None:
        compiler = find_cpp_compiler()
        if compiler is None:
            self.skipTest("C++ compiler unavailable")

        for generator in ("static-cpp", "static-cpp-literal"):
            with self.subTest(generator=generator):
                include_root = self._temp_dir / generator
                out_dir = self._outputs[generator]
                actually_included = _run_cpp_syntax_check(compiler, include_root, out_dir)
                expected_files = set(self._trees[generator].keys())
                self.assertEqual(
                    actually_included,
                    expected_files,
                    f"{generator}: preprocessor did not include the exact generated file set "
                    f"(missing={sorted(expected_files - actually_included)}, "
                    f"unexpected={sorted(actually_included - expected_files)})",
                )


class IndicesBindingTest(unittest.TestCase):
    def test_indices_and_storage_bindings(self) -> None:
        template = """#use .rank .numComponents .offsetToIndices .indicesToOffset .indicesGet .indicesSet
#use .getByOffset .setByOffset
#param has_input
$MAIN {
  let rank = output.rank;
#if has_input
  let logical_rank = logical.rank;
  let logical_components = logical.numComponents;
  var pos = logical.offsetToIndices(global_idx);
  logical.indicesSet(pos, 0, logical.indicesGet(pos, 0));
  let offset = logical.indicesToOffset(pos);
  let value = data.getByOffset(offset);
  let components = data.numComponents;
  output.setByOffset(global_idx, value);
#endif
}
"""
        checks = """
namespace onnxruntime::webgpu {
using Params = wgsl_gen::TemplateParameter<"indices.wgsl.template">::type;
static_assert(std::is_convertible_v<const ShaderVariableHelper*, decltype(Params::var_logical)>);
static_assert(!std::is_convertible_v<const ShaderIndicesHelper*, decltype(Params::var_data)>);
static_assert(!std::is_convertible_v<const ShaderIndicesHelper*, decltype(Params::var_output)>);
void bind(const ShaderVariableHelper& storage, const ShaderIndicesHelper& indices) {
  Params present{1, &storage, &indices, &storage};
  Params absent{0, nullptr, nullptr, &storage};
}
}
"""
        for generator in ("static-cpp", "static-cpp-literal"):
            with self.subTest(generator=generator), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / "src"
                src.mkdir()
                (src / "indices.wgsl.template").write_text(template, encoding="utf-8")
                out = root / _INCLUDE_PREFIX
                build(source_dirs=[src], out_dir=out, generator=generator, include_path_prefix=_INCLUDE_PREFIX)
                header = (out / "index.h").read_text(encoding="utf-8")
                self.assertIn("const ShaderIndicesHelper* var_logical;", header)
                self.assertIn("const ShaderVariableHelper* var_data;", header)
                self.assertIn("const ShaderVariableHelper* var_output;", header)
                if compiler := find_cpp_compiler():
                    _run_cpp_syntax_check(compiler, root, out, checks)


class InTreeSmokeHelpersTest(unittest.TestCase):
    def test_parse_compiler_included_files_msvc_and_gcc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            include_root = Path(tmp)
            nested_prefix = "nested/wgsl_template_gen/"
            out_dir = include_root / "nested" / "wgsl_template_gen"
            pad_h = out_dir / "generated" / "tensor" / "pad.h"
            skipped_h = out_dir / "generated" / "tensor" / "skipped.h"
            index_h = out_dir / "index.h"
            index_impl_h = out_dir / "index_impl.h"

            # Create files so Path.resolve() exercises filesystem casing normalization on Windows.
            pad_h.parent.mkdir(parents=True, exist_ok=True)
            for path in (index_h, index_impl_h, pad_h):
                path.write_text("", encoding="utf-8")

            # MSVC /sourceDependencies JSON (lowercased Windows paths + unrelated system headers).
            msvc_json = json.dumps(
                {
                    "Version": "1.2",
                    "Data": {
                        "Source": str(include_root / "syntax_check.cc"),
                        "Includes": [
                            "c:\\program files\\msvc\\include\\array",
                            str(index_h).lower() if sys.platform == "win32" else str(index_h),
                            str(index_impl_h),
                            str(pad_h),
                        ],
                    },
                }
            )
            self.assertEqual(
                _parse_msvc_source_dependencies(msvc_json, include_root, out_dir),
                {"index.h", "index_impl.h", "generated/tensor/pad.h"},
            )
            for bad_payload in ("{}", "[]", '{"Data": {"Includes": [123]}}'):
                with self.assertRaisesRegex(AssertionError, "sourceDependencies"):
                    _parse_msvc_source_dependencies(bad_payload, include_root, out_dir)

            # GCC/Clang -H (dot-depth prefix on stderr, absolute and include_root-relative paths).
            gcc_output = "\n".join(
                [
                    ". /usr/include/c++/13/array",
                    f". ./{nested_prefix}generated/../index.h",
                    f". {nested_prefix}index_impl.h",
                    f".. {pad_h}",
                    "Multiple include guards may be useful for:",
                    str(skipped_h),
                ]
            )
            self.assertEqual(
                _parse_gcc_included_files(gcc_output, include_root, out_dir),
                {"index.h", "index_impl.h", "generated/tensor/pad.h"},
            )

    def test_cpp_syntax_check_catches_preprocessor_skipped_include(self) -> None:
        compiler = find_cpp_compiler()
        if compiler is None:
            self.skipTest("C++ compiler unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            include_root = root / "inc"
            out_dir = include_root / _INCLUDE_PREFIX.rstrip("/")
            (src / "tensor").mkdir(parents=True)
            (src / "tensor" / "pad.wgsl.template").write_text("$MAIN {\n  let x = 1u;\n}\n", encoding="utf-8")
            (src / "tensor" / "other.wgsl.template").write_text("$MAIN {\n  let y = 2u;\n}\n", encoding="utf-8")

            build(
                source_dirs=[src],
                out_dir=out_dir,
                generator="static-cpp-literal",
                include_path_prefix=_INCLUDE_PREFIX,
            )
            expected_files = set(read_tree(out_dir).keys())
            self.assertEqual(_run_cpp_syntax_check(compiler, include_root, out_dir), expected_files)

            # Guard pad.h behind a false preprocessor condition: textual #include scanning
            # would still see the directive, but the compiler's include list must miss it.
            index_impl = out_dir / "index_impl.h"
            pad_include = f'#include "{_INCLUDE_PREFIX}generated/tensor/pad.h"'
            wrapped = False
            updated_lines = []
            for line in index_impl.read_text(encoding="utf-8").splitlines():
                if line.startswith(pad_include):
                    wrapped = True
                    updated_lines.extend(["#if 0", line, "#endif"])
                else:
                    updated_lines.append(line)
            self.assertTrue(wrapped, f"Did not find {pad_include} in generated index_impl.h")
            index_impl.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")

            actually_included = _run_cpp_syntax_check(compiler, include_root, out_dir)
            self.assertNotIn("generated/tensor/pad.h", actually_included)
            self.assertEqual(expected_files - actually_included, {"generated/tensor/pad.h"})

    def test_cpp_syntax_check_handles_non_ascii_temp_path(self) -> None:
        compiler = find_cpp_compiler()
        if compiler is None:
            self.skipTest("C++ compiler unavailable")

        prefix = "wgsl_非ASCII_测试_"
        try:
            os.fsencode(prefix)
        except UnicodeEncodeError:
            self.skipTest("Filesystem encoding cannot represent non-ASCII temp path")

        with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
            root = Path(tmp)
            src = root / "src"
            include_root = root / "inc"
            (src / "tensor").mkdir(parents=True)
            (src / "tensor" / "pad.wgsl.template").write_text("$MAIN {\n  let x = 1u;\n}\n", encoding="utf-8")

            for generator in ("static-cpp", "static-cpp-literal"):
                with self.subTest(generator=generator):
                    gen_root = include_root / generator
                    gen_out = gen_root / _INCLUDE_PREFIX.rstrip("/")
                    build(
                        source_dirs=[src],
                        out_dir=gen_out,
                        generator=generator,
                        include_path_prefix=_INCLUDE_PREFIX,
                        preserve_code_reference=True,
                    )
                    expected_files = set(read_tree(gen_out).keys())
                    self.assertEqual(_run_cpp_syntax_check(compiler, gen_root, gen_out), expected_files)

    def test_strip_validated_include_hashes_rejects_omitted_impl_and_bad_digest(self) -> None:
        pad_content = "// generated pad\n"
        other_content = "// generated other\n"
        pad_hash = hashlib.sha256(pad_content.encode("utf-8")).hexdigest()
        other_hash = hashlib.sha256(other_content.encode("utf-8")).hexdigest()
        raw_tree = {
            "index.h": "// index\n",
            "index_impl.h": "",
            "generated/tensor/pad.h": pad_content,
            "generated/tensor/other.h": other_content,
        }
        valid_index_impl = (
            f'#include "{_INCLUDE_PREFIX}generated/tensor/other.h"  // {other_hash}\n'
            f'#include "{_INCLUDE_PREFIX}generated/tensor/pad.h"  // {pad_hash}\n'
        )
        self.assertEqual(
            _strip_validated_include_hashes(valid_index_impl, raw_tree),
            [
                f'#include "{_INCLUDE_PREFIX}generated/tensor/other.h"',
                f'#include "{_INCLUDE_PREFIX}generated/tensor/pad.h"',
                "",
            ],
        )

        omitted_pad = f'#include "{_INCLUDE_PREFIX}generated/tensor/other.h"  // {other_hash}\n'
        with self.assertRaisesRegex(AssertionError, "generated/tensor/pad.h"):
            _strip_validated_include_hashes(omitted_pad, raw_tree)

        zero_digest = (
            f'#include "{_INCLUDE_PREFIX}generated/tensor/other.h"  // {"0" * 64}\n'
            f'#include "{_INCLUDE_PREFIX}generated/tensor/pad.h"  // {"0" * 64}\n'
        )
        with self.assertRaisesRegex(AssertionError, "SHA-256 mismatch"):
            _strip_validated_include_hashes(zero_digest, raw_tree)

    def test_str_identifier_scan_ignores_comments_and_string_literals(self) -> None:
        sample = (
            "// 1 | // harmless __str_987654\n"
            "/* block comment __str_888888 */\n"
            'ss << "literal __str_777777";\n'
            "ss << __str_0;\n"
        )
        code_only = _strip_cpp_comments_and_strings(sample)
        self.assertEqual([m.group(1) for m in _DANGLING_STR_RE.finditer(code_only)], ["0"])

        with_bare_ref = sample + "ss << __str_987654;\n"
        self.assertEqual(
            [m.group(1) for m in _DANGLING_STR_RE.finditer(_strip_cpp_comments_and_strings(with_bare_ref))],
            ["0", "987654"],
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
