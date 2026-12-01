# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from create_cases_from_json import case_directory_name, generate
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = None


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cases = self.root / "cases"
        generate(ROOT / "cases/basic.json", self.cases)
        self.profile = {"schema_version": 1, "kind": "builtin", "ep_name": "CPUExecutionProvider"}
        self.scalar_id = "ai.onnx.Mul.opset14.float32_scalar"
        self.scalar = self.cases / case_directory_name(self.scalar_id)
        self.add = self.cases / case_directory_name("ai.onnx.Add.opset14.float32_broadcast")

    def replay(self, expected_code=0, cases=None):
        profile = self.root / "profile.json"
        report = self.root / "report.json"
        profile.write_text(json.dumps(self.profile), encoding="utf-8")
        command = [
            str(SETTINGS.runner),
            "--runtime",
            str(SETTINGS.runtime),
            "--profile",
            str(profile),
            "--cases",
            str(cases or self.cases),
            "--report",
            str(report),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, expected_code, result.stdout + result.stderr)
        if expected_code == 2:
            self.assertFalse(report.exists())
            return result.stderr
        return json.loads(report.read_text(encoding="utf-8"))

    def manifest(self, **changes):
        path = self.scalar / "case.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document.update(changes)
        path.write_text(json.dumps(document), encoding="utf-8")

    def wrong_expected(self):
        path = self.scalar / "test_data_set_0/output_0.pb"
        expected = numpy_helper.to_array(onnx.load_tensor(path)).copy()
        tensor = numpy_helper.from_array(expected + np.float32(1), name="Y")
        path.write_bytes(tensor.SerializeToString())

    def plugin(self):
        if SETTINGS.plugin_library is None:
            self.skipTest("Pass --plugin-library to validate plugin execution")
        self.profile = {
            "schema_version": 1,
            "kind": "plugin",
            "ep_name": "ConformanceExampleEP",
            "registration_name": "ConformanceExampleEP",
            "library": str(SETTINGS.plugin_library),
        }

    def test_cpu_execution(self):
        report = self.replay()
        self.assertEqual(report["passed"], 3)
        for result in report["results"]:
            self.assertEqual(result["status"], "PASS")
            self.assertNotIn("assignment", result)
            manifest = json.loads(
                (self.cases / case_directory_name(result["id"]) / "case.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["source"], manifest["source"])

    def test_contrib_domain_execution(self):
        definitions = self.root / "gelu.json"
        definitions.write_text(
            json.dumps(
                {
                    "cases": [
                        {
                            "id": "com.microsoft.Gelu.opset1.float32_vector",
                            "domain": "com.microsoft",
                            "operator": "Gelu",
                            "opset": 1,
                            "inputs": [{"name": "X", "shape": [3], "values": [-1, 0, 1]}],
                            "outputs": [{"name": "Y", "shape": [3], "values": [-0.15865525, 0, 0.84134475]}],
                            "comparison": {"atol": 1e-6, "rtol": 0, "nan_equal": False},
                        }
                    ],
                }
            )
        )
        cases = self.root / "contrib-cases"
        generate(definitions, cases)
        report = self.replay(cases=cases)
        self.assertEqual(report["passed"], 1)
        result = report["results"][0]
        self.assertEqual(result["id"], "com.microsoft.Gelu.opset1.float32_vector")
        self.assertEqual(result["status"], "PASS")

    def test_native_execution_without_source_or_python(self):
        staging = self.root / "native"
        staging.mkdir()
        runner = Path(shutil.copy2(SETTINGS.runner, staging))
        runtime = Path(shutil.copy2(SETTINGS.runtime, staging))
        shutil.copytree(self.cases, staging / "cases")
        (staging / "profile.json").write_text(json.dumps(self.profile), encoding="utf-8")
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["PATH"] = str(Path(os.environ["SYSTEMROOT"]) / "System32") if os.name == "nt" else "/usr/bin:/bin"
        command = [
            str(runner),
            "--runtime",
            runtime.name,
            "--profile",
            "profile.json",
            "--cases",
            "cases",
            "--report",
            "report.json",
        ]
        result = subprocess.run(command, cwd=staging, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads((staging / "report.json").read_text())["passed"], 3)
        if SETTINGS.plugin_library:
            plugin = Path(shutil.copy2(SETTINGS.plugin_library, staging))
            profile = {
                "schema_version": 1,
                "kind": "plugin",
                "ep_name": "ConformanceExampleEP",
                "registration_name": "ConformanceExampleEP",
                "library": str(plugin),
            }
            (staging / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
            command[command.index("--cases") + 1] = str(Path("cases") / self.scalar.name)
            result = subprocess.run(command, cwd=staging, env=environment, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((staging / "report.json").read_text())
            self.assertEqual(report["passed"], 1)

    def test_wrong_expected_fails(self):
        self.wrong_expected()
        report = self.replay(1, self.scalar)
        self.assertEqual(report["results"][0]["phase"], "execution_or_comparison")

    def test_multiple_outputs_match_by_name_and_all_are_checked(self):
        document = json.loads((self.scalar / "case.json").read_text(encoding="utf-8"))
        node = onnx.helper.make_node(
            "Split", ["X"], ["first", "second"], name=document["required_nodes"][0], axis=0, split=[1, 2]
        )
        graph = onnx.helper.make_graph(
            [node],
            "multiple_outputs",
            [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [3])],
            [
                onnx.helper.make_tensor_value_info("first", onnx.TensorProto.FLOAT, [1]),
                onnx.helper.make_tensor_value_info("second", onnx.TensorProto.FLOAT, [2]),
            ],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 11)], ir_version=10)
        onnx.save_model(model, self.scalar / document["model"])
        for filename, name, values in (
            ("input.pb", "X", [2, 4, 6]),
            ("first.pb", "first", [2]),
        ):
            onnx.save_tensor(
                numpy_helper.from_array(np.asarray(values, dtype=np.float32), name), self.scalar / filename
            )
        comparison = {name: {"atol": 0, "rtol": 0, "nan_equal": False} for name in ("first", "second")}
        for output_paths in (["first.pb", "second.pb"], ["second.pb", "first.pb"]):
            with self.subTest(output_paths=output_paths):
                self.manifest(datasets=[{"inputs": ["input.pb"], "outputs": output_paths}], comparison=comparison)
                for values, expected_code in (([4, 6], 0), ([4, 7], 1)):
                    onnx.save_tensor(
                        numpy_helper.from_array(np.asarray(values, dtype=np.float32), "second"),
                        self.scalar / "second.pb",
                    )
                    report = self.replay(expected_code, self.scalar)
                    if expected_code:
                        self.assertEqual(report["results"][0]["phase"], "execution_or_comparison")
                    else:
                        self.assertEqual(report["passed"], 1)

    def test_report_write_failure_is_error(self):
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(self.profile), encoding="utf-8")
        result = subprocess.run(
            [
                str(SETTINGS.runner),
                "--runtime",
                str(SETTINGS.runtime),
                "--profile",
                str(profile),
                "--cases",
                str(self.cases),
                "--report",
                str(self.root),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Cannot write", result.stderr)

    def test_invalid_arguments_return_nonzero(self):
        for arguments in ([], ["--runtime"], ["--unknown", "x"], ["--cases", "a", "--cases", "b"]):
            with self.subTest(arguments=arguments):
                result = subprocess.run([str(SETTINGS.runner), *arguments], capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("Usage:", result.stderr)
                self.assertIn("--help", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_help(self):
        for option in ("--help", "-h"):
            with self.subTest(option=option):
                result = subprocess.run(
                    [str(SETTINGS.runner), "--unknown", option], capture_output=True, text=True, check=False
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue(result.stdout.startswith("Usage:"))
                for text in ("--runtime", "--profile", "--cases", "--report", "Exit codes:"):
                    self.assertIn(text, result.stdout)

    def test_report_on_stdout_without_report_option(self):
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(self.profile), encoding="utf-8")
        command = [str(SETTINGS.runner), "--runtime", str(SETTINGS.runtime), "--profile", str(profile)]
        command += ["--cases", str(self.cases)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["passed"], 3)
        self.assertIn("PASS: 3 passed", result.stderr)

        report = self.root / "report.json"
        result = subprocess.run([*command, "--report", str(report)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["passed"], 3)

    def test_wrong_shape_fails(self):
        path = self.scalar / "test_data_set_0/output_0.pb"
        tensor = onnx.load_tensor(path)
        tensor.dims.append(1)
        path.write_bytes(tensor.SerializeToString())
        self.assertEqual(self.replay(1, self.scalar)["results"][0]["phase"], "execution_or_comparison")

    def test_missing_required_node_rejected(self):
        self.manifest(required_nodes=["missing"])
        self.assertIn("Required node absent", self.replay(2))

    def test_empty_datasets_rejected(self):
        self.manifest(datasets=[])
        self.assertIn("no datasets", self.replay(2))

    def test_unknown_schema_rejected(self):
        self.manifest(schema_version=2)
        self.replay(2)

    def test_fractional_repeat_count_rejected(self):
        self.manifest(repeat_count=1.5)
        self.assertIn("Unsupported field", self.replay(2))

    def test_excessive_repeat_count_rejected(self):
        self.manifest(repeat_count=2**32 + 1)
        self.assertIn("Unsupported field", self.replay(2))

    def test_removed_provider_name_rejected(self):
        self.profile["provider_name"] = "CPU"
        self.assertIn("Unsupported field", self.replay(2))

    def test_removed_cpu_kind_rejected(self):
        self.profile["kind"] = "cpu"
        self.assertIn("Unknown target kind", self.replay(2))

    def test_nonobject_options_rejected(self):
        self.profile["options"] = []
        self.replay(2)

    def test_multiple_datasets_execute(self):
        path = self.scalar / "case.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        self.manifest(datasets=document["datasets"] * 2)
        self.assertEqual(self.replay(cases=self.scalar)["passed"], 1)

    def test_unrepresentable_definitions_rejected(self):
        original = json.loads((ROOT / "cases/basic.json").read_text(encoding="utf-8"))
        mutations = (
            ("case", "repeat_count", 2),
            ("case", "attributes", {}),
            ("input", "dtype", "int64"),
            ("input", "initializer", "false"),
            ("input", "values", ["2"]),
            ("output", "initializer", True),
        )
        for target, field, value in mutations:
            with self.subTest(target=target, field=field):
                document = json.loads(json.dumps(original))
                case = document["cases"][0]
                definition = case if target == "case" else case[f"{target}s"][0]
                definition[field] = value
                path = self.root / "invalid-definition.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(ValueError):
                    generate(path, self.root / "invalid-cases")
                self.assertFalse((self.root / "invalid-cases").exists())

    def test_irrelevant_profile_fields_rejected(self):
        self.profile["library"] = "ignored.dll"
        self.assertIn("Unsupported field", self.replay(2))

    def test_unknown_field_rejected(self):
        self.manifest(ignored_assertion=True)
        self.assertIn("Unsupported field", self.replay(2))

    def test_invalid_source_rejected(self):
        path = self.scalar / "case.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for source in (None, {}, [], "source.json"):
            with self.subTest(source=source):
                self.manifest(source=source)
                self.assertIn("source provenance", self.replay(2))

        del original["source"]
        path.write_text(json.dumps(original), encoding="utf-8")
        self.replay(2)

    def test_parent_path_rejected(self):
        self.manifest(model="../model.onnx")
        self.assertIn("escape", self.replay(2))

    def test_invalid_tensor_rejected(self):
        path = self.scalar / "test_data_set_0/output_0.pb"
        tensor = onnx.load_tensor(path)
        tensor.raw_data = b""
        path.write_bytes(tensor.SerializeToString())
        self.assertIn("tensor data size", self.replay(2))

    def test_contradictory_tensor_payload_rejected(self):
        path = self.scalar / "test_data_set_0/output_0.pb"
        tensor = onnx.load_tensor(path)
        tensor.int32_data.append(6)
        path.write_bytes(tensor.SerializeToString())
        self.assertIn("float32", self.replay(2))

    def test_invalid_tolerance_rejected(self):
        self.manifest(comparison={"Y": {"atol": -1, "rtol": 0, "nan_equal": True}})
        self.replay(2)

    def test_exact_comparison_executes(self):
        self.manifest(comparison={"Y": {"atol": 0, "rtol": 0, "nan_equal": True}})
        self.assertEqual(self.replay(cases=self.scalar)["passed"], 1)

    def test_float32_boundaries_replay(self):
        document = json.loads((self.scalar / "case.json").read_text())
        dataset = document["datasets"][0]
        absolute = np.float32(2**-24)
        relative = np.nextafter(absolute, np.float32(0))
        for expected, actual, atol, rtol, expected_code in (
            (np.float32(1), np.nextafter(np.float32(1), np.float32(2)), absolute, relative, 0),
            (np.finfo(np.float32).max, np.float32(np.inf), 0, 0, 1),
            (np.finfo(np.float32).max, np.float32(-np.inf), 0, 0, 1),
        ):
            with self.subTest(expected=expected, actual=actual):
                for relative_path, value in zip(dataset["inputs"], (actual, 1), strict=True):
                    path = self.scalar / relative_path
                    tensor = onnx.load_tensor(path)
                    path.write_bytes(
                        numpy_helper.from_array(
                            np.full(tensor.dims, value, dtype=np.float32), tensor.name
                        ).SerializeToString()
                    )
                path = self.scalar / dataset["outputs"][0]
                tensor = onnx.load_tensor(path)
                path.write_bytes(
                    numpy_helper.from_array(
                        np.full(tensor.dims, expected, dtype=np.float32), tensor.name
                    ).SerializeToString()
                )
                policy = {"atol": float(atol), "rtol": float(rtol), "nan_equal": True}
                self.manifest(comparison={"Y": policy})
                report = self.replay(expected_code, self.scalar)
                if expected_code:
                    self.assertEqual(report["results"][0]["phase"], "execution_or_comparison")
                else:
                    self.assertEqual(report["passed"], 1)

    def test_comparison_mode_field_rejected(self):
        for mode in ("default", "op_tester_float32", "unknown"):
            with self.subTest(mode=mode):
                self.manifest(comparison={"Y": {"atol": 0, "rtol": 0, "nan_equal": True, "mode": mode}})
                self.assertIn("Unsupported field", self.replay(2))

    def test_tolerances_must_fit_float32(self):
        for absolute, relative in ((1e100, 0), (0, 1e100)):
            with self.subTest(absolute=absolute, relative=relative):
                self.manifest(comparison={"Y": {"atol": absolute, "rtol": relative, "nan_equal": True}})
                self.assertIn("fit float32", self.replay(2))

    def test_nonfloat_initializer_rejected(self):
        case = self.cases / case_directory_name("ai.onnx.Mul.opset14.float32_initializer")
        path = case / "model.onnx"
        model = onnx.load_model(path)
        model.graph.initializer[0].data_type = onnx.TensorProto.INT64
        path.write_bytes(model.SerializeToString())
        self.assertIn("float32", self.replay(2, case))

    def test_unregistered_domain_fails_session_not_artifact_validation(self):
        path = self.scalar / "model.onnx"
        model = onnx.load_model(path)
        model.graph.node[0].domain = "test.unregistered"
        model.opset_import.add(domain="test.unregistered", version=1)
        path.write_bytes(model.SerializeToString())
        report = self.replay(1, self.scalar)
        self.assertEqual(report["results"][0]["phase"], "session")
        self.assertIn("test.unregistered", report["results"][0]["reason"])
        self.assertIn("not a registered", report["results"][0]["reason"])

    def test_duplicate_case_rejected(self):
        shutil.copytree(self.scalar, self.cases / "duplicate")
        self.assertIn("Duplicate case ID", self.replay(2))

    def test_empty_selection_rejected(self):
        empty = self.root / "empty"
        empty.mkdir()
        self.assertIn("No cases selected", self.replay(2, empty))

    def test_unmatched_skip_reported(self):
        self.profile["skips"] = {"unknown": "not a waiver"}
        report = self.replay()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["skipped"], 0)
        self.assertEqual(report["unmatched_skips"], ["unknown"])

    def test_profile_applies_to_case_subset(self):
        self.profile["skips"] = {"ai.onnx.Add.opset14.float32_broadcast": "not under test"}
        report = self.replay(cases=self.scalar)
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["unmatched_skips"], ["ai.onnx.Add.opset14.float32_broadcast"])

    def test_empty_skip_reason_rejected(self):
        self.profile["skips"] = {self.scalar_id: ""}
        self.assertIn("nonempty reasons", self.replay(2))

    def test_all_skipped_is_not_green(self):
        self.profile["skips"] = {self.scalar_id: "test all-skipped disposition"}
        report = self.replay(1, self.scalar)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["passed"], 0)
        self.assertEqual(report["results"][0]["status"], "SKIP")

    def test_missing_provider_rejected(self):
        self.profile.update(kind="builtin", ep_name="MissingExecutionProvider")
        self.assertIn("unavailable", self.replay(2))

    def test_generation_is_deterministic_and_immutable(self):
        other = self.root / "other"
        generate(ROOT / "cases/basic.json", other)

        def hashes(root):
            return {
                path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob("*")
                if path.is_file()
            }

        self.assertEqual(hashes(self.cases), hashes(other))
        with self.assertRaisesRegex(ValueError, "already exists"):
            generate(ROOT / "cases/basic.json", other)

    def test_plugin_mul(self):
        self.plugin()
        report = self.replay(cases=self.scalar)
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["profile"]["ep_name"], "ConformanceExampleEP")

    def test_plugin_initializer(self):
        self.plugin()
        report = self.replay(cases=self.cases / case_directory_name("ai.onnx.Mul.opset14.float32_initializer"))
        self.assertEqual(report["passed"], 1)

    def test_plugin_wrong_expected_fails(self):
        self.plugin()
        self.wrong_expected()
        report = self.replay(1, self.scalar)
        self.assertEqual(report["results"][0]["phase"], "execution_or_comparison")

    def test_plugin_unsupported_add_cannot_fall_back(self):
        self.plugin()
        report = self.replay(1, self.add)
        self.assertEqual(report["results"][0]["phase"], "session")
        self.assertIn("fallback", report["results"][0]["reason"].lower())

    def test_plugin_unavailable_device_is_error(self):
        self.plugin()
        self.profile["device_index"] = 100000
        self.assertIn("device is unavailable", self.replay(2))

    def test_plugin_cannot_select_preexisting_provider(self):
        self.plugin()
        self.profile["ep_name"] = "CPUExecutionProvider"
        report = self.replay(2, self.scalar)
        self.assertIn("Requested plugin device is unavailable", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--plugin-library", type=Path)
    SETTINGS, remaining = parser.parse_known_args()
    SETTINGS.runner = SETTINGS.runner.resolve()
    SETTINGS.runtime = SETTINGS.runtime.resolve()
    if SETTINGS.plugin_library:
        SETTINGS.plugin_library = SETTINGS.plugin_library.resolve()
    unittest.main(argv=[__file__, *remaining])
