# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import contextlib
import io
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_capi_exception_boundary as checker


class CapiExceptionBoundaryCheckerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "boundary.cc"
        self.source.write_text(
            "ORT_API_STATUS_IMPL(OrtApis::Example, int value) {\n  API_IMPL_BEGIN\n  return nullptr;\n  API_IMPL_END\n}\n",
            encoding="utf-8",
        )

    def invoke(self, *roots):
        output = io.StringIO()
        with (
            unittest.mock.patch.object(
                sys, "argv", ["checker", *[arg for root in roots for arg in ("--root", str(root))], "--list"]
            ),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            result = checker.main()
        return result, output.getvalue()

    def test_repo_relative_root(self):
        repo_root = Path(checker.__file__).resolve().parents[2]
        relative_root = self.root.relative_to(repo_root)
        result, output = self.invoke(relative_root)
        self.assertEqual(result, 0, output)
        self.assertIn((relative_root / "boundary.cc").as_posix(), output)

    def test_absolute_root_outside_repo(self):
        with unittest.mock.patch.object(
            checker, "__file__", str(self.root / "other" / "tools" / "ci_build" / "checker.py")
        ):
            result, output = self.invoke(self.root)
        self.assertEqual(result, 0, output)
        self.assertIn(self.source.as_posix(), output)

    def test_missing_both_macros_warns_even_when_other_function_is_balanced(self):
        with self.source.open("a", encoding="utf-8") as file:
            file.write("ORT_API_STATUS_IMPL(OrtApis::Unguarded, int value) { return nullptr; }\n")
        result, output = self.invoke(self.root)
        self.assertEqual(result, 0, output)
        self.assertIn("warning:", output)
        self.assertIn("OrtApis::Unguarded: expected one opening and one closing boundary", output)
        self.assertIn("found 0 opening, 0 closing", output)
        self.assertIn("Audited 2 ORT_API_STATUS_IMPL definition(s); 1 advisory finding(s).", output)

    def test_missing_closing_boundary_warns(self):
        self.source.write_text(
            "ORT_API_STATUS_IMPL(OrtApis::MissingEnd) { API_IMPL_BEGIN return nullptr; }\n", encoding="utf-8"
        )
        result, output = self.invoke(self.root)
        self.assertEqual(result, 0, output)
        self.assertIn("found 1 opening, 0 closing", output)

    def test_nested_boundary_does_not_guard_entry_point(self):
        self.source.write_text(
            "ORT_API_STATUS_IMPL(OrtApis::Nested) {\n"
            "  auto helper = [] { API_IMPL_BEGIN return nullptr; API_IMPL_END };\n"
            "  return helper();\n}\n",
            encoding="utf-8",
        )
        result, output = self.invoke(self.root)
        self.assertEqual(result, 0, output)
        self.assertIn("boundary macros are inside a nested block", output)

    def test_code_outside_boundary_warns(self):
        self.source.write_text(
            "ORT_API_STATUS_IMPL(OrtApis::Partial) {\n"
            "#if 1\n  API_IMPL_BEGIN\n  return nullptr;\n  API_IMPL_END\n"
            '#else\n  return OrtApis::CreateStatus(ORT_FAIL, "unwrapped");\n#endif\n}\n',
            encoding="utf-8",
        )
        result, output = self.invoke(self.root)
        self.assertEqual(result, 0, output)
        self.assertIn("unexpected code outside the boundary macros", output)

    def test_default_roots_include_framework_and_providers(self):
        session = self.root / "onnxruntime" / "core" / "session"
        framework = self.root / "onnxruntime" / "core" / "framework"
        providers = self.root / "onnxruntime" / "core" / "providers" / "cpu"
        util = self.root / "onnxruntime" / "core" / "util"
        training = self.root / "orttraining" / "orttraining" / "training_api"
        session.mkdir(parents=True)
        framework.mkdir(parents=True)
        providers.mkdir(parents=True)
        util.mkdir(parents=True)
        training.mkdir(parents=True)
        (session / "entry.cc").write_text(self.source.read_text(encoding="utf-8"), encoding="utf-8")
        (framework / "entry.cc").write_text(
            "ORT_API_STATUS_IMPL(OrtApis::Unwrapped) { return nullptr; }\n", encoding="utf-8"
        )
        (providers / "entry.cc").write_text(
            "ORT_API_STATUS_IMPL(OrtApis::Provider) { return nullptr; }\n", encoding="utf-8"
        )
        (util / "entry.cc").write_text(self.source.read_text(encoding="utf-8"), encoding="utf-8")
        (training / "entry.cc").write_text(self.source.read_text(encoding="utf-8"), encoding="utf-8")
        with unittest.mock.patch.object(checker, "__file__", str(self.root / "tools" / "ci_build" / "checker.py")):
            result, output = self.invoke()
        self.assertEqual(result, 0, output)
        self.assertIn("onnxruntime/core/framework/entry.cc", output)
        self.assertIn("OrtApis::Unwrapped", output)
        self.assertIn("onnxruntime/core/providers/cpu/entry.cc", output)
        self.assertIn("OrtApis::Provider", output)

    def test_missing_framework_directory_reports_scan_error(self):
        session = self.root / "onnxruntime" / "core" / "session"
        training = self.root / "orttraining" / "orttraining" / "training_api"
        session.mkdir(parents=True)
        training.mkdir(parents=True)
        (session / "entry.cc").write_text(self.source.read_text(encoding="utf-8"), encoding="utf-8")
        (training / "entry.cc").write_text(self.source.read_text(encoding="utf-8"), encoding="utf-8")
        with unittest.mock.patch.object(checker, "__file__", str(self.root / "tools" / "ci_build" / "checker.py")):
            result, output = self.invoke()
        self.assertEqual(result, 2, output)
        self.assertIn("error: root directory not found: onnxruntime/core/framework", output)

    def test_missing_root_reports_usage_error(self):
        result, output = self.invoke(self.root / "missing")
        self.assertEqual(result, 2, output)
        self.assertIn("root directory not found", output)

    def test_empty_root_reports_scan_error(self):
        self.source.unlink()
        result, output = self.invoke(self.root)
        self.assertEqual(result, 2, output)
        self.assertIn("no ORT_API_STATUS_IMPL definitions found", output)

    def test_macro_definitions_strings_and_comments_are_not_call_sites(self):
        checked, findings = checker.check_source(
            "#define ORT_TEST_DEFINE_API \\\n"
            "  ORT_API_STATUS_IMPL(OrtApis::Generated) { API_IMPL_BEGIN return nullptr; API_IMPL_END }\n"
            "// ORT_API_STATUS_IMPL(OrtApis::Comment) { API_IMPL_BEGIN API_IMPL_END }\n"
            'const char* s = "ORT_API_STATUS_IMPL(OrtApis::Literal) { API_IMPL_BEGIN API_IMPL_END }";\n'
            "ORT_API_STATUS_IMPL(OrtApis::Real) { /* API_IMPL_BEGIN */\n"
            "  TENSOR_READ_API_BEGIN\n  return nullptr;\n  API_IMPL_END\n}\n"
        )
        self.assertEqual((checked, findings), (1, []))

    def test_only_ort_api_status_impl_definitions_are_audited(self):
        checked, findings = checker.check_source(
            "OrtStatus* ORT_API_CALL OrtApis::Handwritten() NO_EXCEPTION { return nullptr; }\n"
            "ORT_API_STATUS_IMPL(OrtApis::Macro) { API_IMPL_BEGIN return nullptr; API_IMPL_END }\n"
        )
        self.assertEqual((checked, findings), (1, []))


if __name__ == "__main__":
    unittest.main()
