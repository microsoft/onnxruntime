# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import onnx
from ci.package_artifacts import ROOT, check_generated, create, seal, verify, verify_all
from create_cases_from_json import (
    case_directory_name,
    generate,
    identity,
    materialize,
    validate_fields,
    verify_generated,
)
from package_source_kit import create as create_source_kit


class BuildConfigurationTest(unittest.TestCase):
    def test_explicit_mode_and_language_standard(self):
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("CMake is required for the standalone configuration check")
        dependencies = (
            "EP_OP_CONFORMANCE_JSON_INCLUDE_DIR",
            "EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR",
            "EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR",
            "EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY",
            "EP_OP_CONFORMANCE_PROTOBUF_LIBRARY",
        )
        for standard, supplied, build_tests, error in (
            (17, dependencies, True, "requires at least C++20"),
            (98, dependencies, True, "requires at least C++20"),
            *(
                (23, dependencies[:index] + dependencies[index + 1 :], True, f"missing {name}")
                for index, name in enumerate(dependencies)
            ),
            (23, dependencies, True, ""),
            (23, dependencies, False, ""),
            (23, dependencies[:1], True, "Set all dependency paths or leave all unset"),
        ):
            with (
                self.subTest(standard=standard, supplied=supplied, build_tests=build_tests),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                result = subprocess.run(
                    [
                        cmake,
                        "-S",
                        str(ROOT / "runner"),
                        "-B",
                        str(root / "build"),
                        "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                        f"-DEP_OP_CONFORMANCE_BUILD_TESTS={'ON' if build_tests else 'OFF'}",
                        *[f"-D{name}={'unused' if name in supplied else ''}" for name in dependencies],
                        f"-DCMAKE_CXX_STANDARD={standard}",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if error:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, " ".join((result.stdout + result.stderr).split()))
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    cache = (root / "build/CMakeCache.txt").read_text(encoding="utf-8")
                    self.assertIn("CMAKE_PROJECT_NAME:STATIC=ort_ep_op_conformance", cache)
                    self.assertIn("CMAKE_CXX_STANDARD:UNINITIALIZED=23", cache)
                    self.assertNotIn("EP_OP_CONFORMANCE_FETCH_DEPS", cache)
                    self.assertNotIn("EP_OP_CONFORMANCE_ORT_INCLUDE_DIR", cache)
                    self.assertNotIn("BUILD_TESTING:", cache)
                    for suffix in ("RUNTIME", "PLUGIN", "CPP_CASES"):
                        self.assertNotIn(f"EP_OP_CONFORMANCE_TEST_{suffix}:", cache)
                    targets = (root / "build/CMakeFiles/TargetDirectories.txt").read_text(encoding="utf-8")
                    self.assertIn("ep_op_conformance_test_runner.dir", targets)
                    self.assertEqual("ep_op_conformance_comparison_test.dir" in targets, build_tests)
                    ctest = root / "build/CTestTestfile.cmake"
                    if build_tests:
                        registered_tests = ctest.read_text(encoding="utf-8")
                        self.assertIn("ep_op_conformance_comparison", registered_tests)
                        self.assertNotIn("ep_op_conformance_runner", registered_tests)
                    else:
                        self.assertFalse(ctest.exists())

    @unittest.skipUnless((ROOT.parents[2] / "cmake/CMakeLists.txt").is_file(), "Parent build is not in the source kit")
    def test_parent_runner_requires_exceptions(self):
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("CMake is required for the parent-build configuration check")
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [
                    cmake,
                    "-S",
                    str(ROOT.parents[2] / "cmake"),
                    "-B",
                    str(Path(temporary) / "build"),
                    "-Donnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON",
                    "-Donnxruntime_BUILD_SHARED_LIB=ON",
                    "-Donnxruntime_MINIMAL_BUILD=OFF",
                    "-Donnxruntime_EXTENDED_MINIMAL_BUILD=OFF",
                    "-Donnxruntime_DISABLE_EXCEPTIONS=ON",
                    "-Donnxruntime_ENABLE_PYTHON=OFF",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires C++ exceptions", result.stdout + result.stderr)


class DefinitionFieldsTest(unittest.TestCase):
    def test_required_and_optional_fields_accepted(self):
        validate_fields({"name": "X"}, ("name",), ("initializer",))
        validate_fields({"name": "X", "initializer": True}, ("name",), ("initializer",))

    def test_missing_fields_listed_in_sorted_order(self):
        with self.assertRaises(ValueError) as error:
            validate_fields({}, ("zebra", "alpha"))
        self.assertEqual(str(error.exception), "Invalid definition fields: missing: alpha, zebra")

    def test_unsupported_fields_listed_in_sorted_order(self):
        with self.assertRaises(ValueError) as error:
            validate_fields({"name": "X", "zebra": 0, "alpha": 0}, ("name",))
        self.assertEqual(str(error.exception), "Invalid definition fields: unsupported: alpha, zebra")

    def test_missing_and_unsupported_fields_both_listed(self):
        with self.assertRaises(ValueError) as error:
            validate_fields({"extra": 0}, ("name",), ("initializer",))
        self.assertEqual(str(error.exception), "Invalid definition fields: missing: name; unsupported: extra")

    def test_nonobject_reports_actual_type(self):
        for value in (None, [], "text", 1):
            with self.subTest(value=value), self.assertRaises(ValueError) as error:
                validate_fields(value, ("name",))
            self.assertEqual(str(error.exception), f"Expected a definition object, got {type(value).__name__}")


class CaseNamingTest(unittest.TestCase):
    def test_prefixed_portable_names(self):
        for case_id in (
            "ai.onnx.Mul.opset14.float32_scalar",
            "CON.example.Mul.opset14.Mixed_types2",
            "nul.Mul.opset14.basic",
            "COM1.Mul.opset14.basic",
            "LPT9.Mul.opset14.basic",
            "ai.onnx.Mul.opset14." + "a" * 128,
        ):
            with self.subTest(identity=case_id):
                self.assertEqual(case_directory_name(case_id), f"case-{case_id}")

    def test_invalid_components_rejected(self):
        for case_id in (
            None,
            "",
            ".",
            "..",
            "ai..Mul.opset14.basic",
            "ai.onnx.Mul.opset0.basic",
            "ai.onnx.Mul.opset14.float32.scalar",
            "ai.onnx.Mul.opset14.float32-scalar",
            "ai.onnx.Mul.opset14.",
            "ai.onnx.Mul.opset14.a/b",
            "ai.onnx.Mul.opset14.a\\b",
            "ai.onnx.Mul.opset14.a:b",
            "ai.onnx.Mul.opset14.a b",
            "ai.onnx.Mul.opset14.\u00e9",
        ):
            with self.subTest(identity=case_id), self.assertRaisesRegex(ValueError, "Invalid case ID"):
                case_directory_name(case_id)


class GenerationTest(unittest.TestCase):
    def test_direct_and_build_output_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = ROOT / "tools/create_cases_from_json.py"
            arguments = [sys.executable, "-B", str(script), "--definitions", str(ROOT / "cases/basic.json")]
            for destination in (("--output", root / "direct"), ("--build-output", root / "build")):
                subprocess.run([*arguments, destination[0], str(destination[1])], check=True, capture_output=True)
            metadata = json.loads((root / "build/current.json").read_text())
            generated = root / "build" / metadata["directory"]
            expected = {
                path.relative_to(root / "direct"): path.read_bytes()
                for path in (root / "direct").rglob("*")
                if path.is_file()
            }
            self.assertEqual(
                expected,
                {path.relative_to(generated): path.read_bytes() for path in generated.rglob("*") if path.is_file()},
            )
            self.assertEqual(metadata["directory"], "cases")
            subprocess.run(
                [*arguments, "--build-output", str(root / "build"), "--verify"], check=True, capture_output=True
            )
            for invalid in (
                ("--output", str(root / "new"), "--verify"),
                ("--output", str(root / "new"), "--build-output", str(root / "build")),
            ):
                result = subprocess.run([*arguments, *invalid], check=False, capture_output=True)
                self.assertEqual(result.returncode, 2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.definitions = self.root / "basic.json"
        self.definitions.write_bytes((ROOT / "cases/basic.json").read_bytes())
        self.destination = self.root / "output" / "cases"

    def test_operator_domain_and_opset_preserved(self):
        document = json.loads(self.definitions.read_text())
        document["cases"] = [document["cases"][0]]
        case = document["cases"][0]
        case.update(id="com.example.Mul.opset3.float32_scalar", domain="com.example", opset=3)
        self.definitions.write_text(json.dumps(document))
        generate(self.definitions, self.destination)
        model = onnx.load(self.destination / case_directory_name(case["id"]) / "model.onnx")
        self.assertEqual(model.graph.node[0].domain, "com.example")
        self.assertEqual([(entry.domain, entry.version) for entry in model.opset_import], [("com.example", 3)])

    def test_explicit_onnx_domains_preserve_existing_artifacts(self):
        document = json.loads(self.definitions.read_text())
        generate(self.definitions, self.destination)
        expected = {
            path.relative_to(self.destination): path.read_bytes()
            for path in self.destination.rglob("*")
            if path.is_file()
        }
        for index, domain in enumerate(("", "ai.onnx")):
            with self.subTest(domain=domain):
                for case in document["cases"]:
                    case["domain"] = domain
                self.definitions.write_text(json.dumps(document))
                destination = self.root / f"explicit-{index}"
                generate(self.definitions, destination)
                self.assertEqual(
                    expected,
                    {
                        path.relative_to(destination): path.read_bytes()
                        for path in destination.rglob("*")
                        if path.is_file()
                    },
                )

    def test_invalid_operator_domain_rejected(self):
        document = json.loads(self.definitions.read_text())
        for domain in (None, False, 1, [], {}):
            with self.subTest(domain=domain):
                document["cases"][0]["domain"] = domain
                self.definitions.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "Invalid operator domain"):
                    generate(self.definitions, self.destination)
                self.assertFalse(self.destination.exists())

    def test_cases_written_before_next_case_is_built(self):
        document = json.loads(self.definitions.read_text())
        original_check = onnx.checker.check_model

        def check_model(model):
            self.assertFalse(self.destination.exists())
            if checker.call_count == 2:
                manifests = list(self.destination.parent.rglob("case.json"))
                self.assertEqual(len(manifests), 1)
                self.assertEqual(json.loads(manifests[0].read_text())["id"], document["cases"][0]["id"])
                self.assertTrue((manifests[0].parent / "model.onnx").is_file())
                self.assertTrue((manifests[0].parent / "test_data_set_0/output_0.pb").is_file())
            original_check(model)

        with patch("create_cases_from_json.onnx.checker.check_model", side_effect=check_model) as checker:
            generate(self.definitions, self.destination)
        self.assertEqual(checker.call_count, len(document["cases"]))
        self.assertEqual(len(list(self.destination.glob("*/case.json"))), len(document["cases"]))
        for path in self.destination.glob("*/case.json"):
            manifest = json.loads(path.read_text())
            self.assertEqual(manifest["source"], {"definition": self.definitions.name})
            self.assertEqual(path.parent.name, f"case-{manifest['id']}")
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])

    def test_case_insensitive_collision_rejected(self):
        document = json.loads(self.definitions.read_text())
        document["cases"][1]["id"] = document["cases"][0]["id"].replace("Mul", "mul")
        self.definitions.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "Duplicate case ID"):
            generate(self.definitions, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_late_validation_failure_cleans_staging(self):
        document = json.loads(self.definitions.read_text())
        document["cases"][-1]["comparison"]["atol"] = -1
        self.definitions.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "Invalid comparison tolerance"):
            generate(self.definitions, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_tolerances_must_fit_float32(self):
        document = json.loads(self.definitions.read_text())
        for key in ("atol", "rtol"):
            with self.subTest(tolerance=key):
                document["cases"][-1]["comparison"] = {"atol": 0, "rtol": 0, "nan_equal": True, key: 1e100}
                self.definitions.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "fit float32"):
                    generate(self.definitions, self.destination)
                self.assertFalse(self.destination.exists())
                self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_write_failure_cleans_staging(self):
        original_write = Path.write_bytes

        def write_bytes(path, contents):
            if path.name == "case.json":
                self.assertTrue((path.parent / "model.onnx").is_file())
                raise OSError("simulated write failure")
            return original_write(path, contents)

        with (
            patch("create_cases_from_json.Path.write_bytes", new=write_bytes),
            self.assertRaisesRegex(OSError, "simulated write failure"),
        ):
            generate(self.definitions, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_publish_failure_cleans_staging(self):
        with (
            patch("create_cases_from_json.Path.rename", side_effect=OSError("simulated rename failure")),
            self.assertRaisesRegex(OSError, "simulated rename failure"),
        ):
            generate(self.definitions, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.iterdir()), [])

    def test_nonempty_destination_created_before_rename_preserved(self):
        original_rename = Path.rename
        sentinel = self.destination / "keep.txt"

        def rename(path, target):
            self.destination.mkdir()
            sentinel.write_text("competing output")
            return original_rename(path, target)

        with patch("create_cases_from_json.Path.rename", new=rename), self.assertRaises(OSError):
            generate(self.definitions, self.destination)
        self.assertEqual(sentinel.read_text(), "competing output")
        self.assertEqual(list(self.destination.iterdir()), [sentinel])
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])

    def test_existing_destination_preserved(self):
        self.destination.mkdir(parents=True)
        sentinel = self.destination / "keep.txt"
        sentinel.write_text("existing output")
        with (
            patch("create_cases_from_json.Path.read_text") as read_text,
            self.assertRaisesRegex(ValueError, "already exists"),
        ):
            generate(self.definitions, self.destination)
        read_text.assert_not_called()
        self.assertEqual(sentinel.read_text(), "existing output")
        self.assertEqual(list(self.destination.iterdir()), [sentinel])

    def test_build_output_replaced_without_retaining_history(self):
        output = self.root / "build"
        materialize(self.definitions, output)
        before = json.loads((output / "current.json").read_text())
        document = json.loads(self.definitions.read_text())
        document["cases"].pop()
        self.definitions.write_text(json.dumps(document))
        materialize(self.definitions, output)
        after = json.loads((output / "current.json").read_text())
        self.assertNotEqual(before["input_digest"], after["input_digest"])
        self.assertEqual({path.name for path in output.iterdir()}, {"cases", "current.json"})
        self.assertEqual(len(list((output / "cases").glob("*/case.json"))), 2)
        self.assertEqual(set(self.root.iterdir()), {self.definitions, output})
        verify_generated(self.definitions, output)

    def test_failed_build_generation_preserves_previous_output(self):
        output = self.root / "build"
        materialize(self.definitions, output)
        original = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
        self.definitions.write_text("invalid JSON")
        with self.assertRaises(json.JSONDecodeError):
            materialize(self.definitions, output)
        self.assertEqual(
            original, {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
        )
        self.assertEqual(set(self.root.iterdir()), {self.definitions, output})

    def test_failed_build_publish_restores_previous_output(self):
        output = self.root / "build"
        materialize(self.definitions, output)
        original = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
        self.definitions.write_text(self.definitions.read_text() + "\n")
        original_rename = Path.rename

        def rename(path, target):
            if path.name == "generated":
                raise OSError("simulated publish failure")
            return original_rename(path, target)

        with (
            patch("create_cases_from_json.Path.rename", new=rename),
            self.assertRaisesRegex(OSError, "publish failure"),
        ):
            materialize(self.definitions, output)
        self.assertEqual(
            original, {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
        )
        self.assertEqual(set(self.root.iterdir()), {self.definitions, output})


class SourceKitTest(unittest.TestCase):
    def test_create_without_runtime_or_plugin(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "source-kit"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "tools/package_source_kit.py"),
                    "--output",
                    str(output),
                    "--revision",
                    "test-revision",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            metadata = verify(output, "source-kit", "test-revision")
            self.assertEqual(metadata["minimum_runtime_api"], 24)
            self.assertIn("runner/CMakeLists.txt", metadata["files"])
            self.assertIn("runner/main.cc", metadata["files"])
            self.assertIn("tools/package_source_kit.py", metadata["files"])
            self.assertIn("TEST_CONTRACTS.md", metadata["files"])
            self.assertEqual(
                (output / "TEST_CONTRACTS.md").read_bytes(), (ROOT / "docs/TEST_CONTRACTS.md").read_bytes()
            )
            self.assertEqual((output / "README.md").read_bytes(), (ROOT / "docs/SOURCE_KIT.md").read_bytes())
            self.assertIn("[test contracts](TEST_CONTRACTS.md)", (output / "README.md").read_text(encoding="utf-8"))
            headers = output / "runner/ort_1_24_4"
            self.assertEqual(len(list(headers.glob("*.h"))), 12)
            self.assertIn("#define ORT_API_VERSION 24", (headers / "onnxruntime_c_api.h").read_text(encoding="utf-8"))
            self.assertFalse((output / "CMakeLists.txt").exists())
            self.assertFalse((output / "CONTRACT.md").exists())
            self.assertFalse((output / "include").exists())
            self.assertFalse(list(output.rglob("*.dll")))
            self.assertFalse(list(output.rglob("*.exe")))

    def test_existing_destination_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "source-kit"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("existing output")
            with self.assertRaisesRegex(ValueError, "immutable"):
                create_source_kit(output, "test-revision")
            self.assertEqual(list(output.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_text(), "existing output")


class InfrastructureTest(unittest.TestCase):
    def setUp(self):
        revision = patch.dict("os.environ", {"GITHUB_SHA": "test-revision"})
        revision.start()
        self.addCleanup(revision.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.definitions = self.root / "basic.json"
        self.definitions.write_bytes((ROOT / "cases/basic.json").read_bytes())
        self.generated = self.root / "generated"
        materialize(self.definitions, self.generated)

    def package(self):
        runtime = self.root / "onnxruntime.dll"
        plugin = self.root / "example_plugin_ep.dll"
        runtime.write_bytes(b"runtime fixture")
        plugin.write_bytes(b"plugin fixture")
        runner = self.root / "runner.exe"
        runner.write_bytes(b"runner fixture")
        output = self.root / "package"
        create(self.generated, runtime, plugin, output, "test-revision", runner)
        return output

    def test_unchanged_generation_reuses_bytes(self):
        positive, metadata = check_generated(self.generated)
        times = {path: path.stat().st_mtime_ns for path in positive.rglob("*") if path.is_file()}
        materialize(self.definitions, self.generated)
        self.assertEqual(metadata, check_generated(self.generated)[1])
        self.assertTrue(all(path.stat().st_mtime_ns == stamp for path, stamp in times.items()))

    def test_generation_records_source_revision(self):
        self.assertEqual(check_generated(self.generated)[1]["source_revision"], "test-revision")

    def test_changed_input_replaces_cases_in_place(self):
        positive, original = check_generated(self.generated)
        document = json.loads(self.definitions.read_text())
        document["cases"][0]["comparison"]["atol"] = 0.25
        self.definitions.write_text(json.dumps(document))
        materialize(self.definitions, self.generated)
        updated, metadata = check_generated(self.generated)
        self.assertEqual(positive, updated)
        self.assertNotEqual(original["input_digest"], metadata["input_digest"])
        self.assertNotEqual(original["files"], metadata["files"])
        self.assertEqual({path.name for path in self.generated.iterdir()}, {"cases", "current.json"})

    def test_mutated_generated_bytes_rejected(self):
        positive, _ = check_generated(self.generated)
        next(positive.rglob("model.onnx")).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "immutable"):
            materialize(self.definitions, self.generated)

    def test_missing_generated_file_rejected(self):
        positive, _ = check_generated(self.generated)
        next(positive.rglob("model.onnx")).unlink()
        with self.assertRaisesRegex(ValueError, "immutable"):
            verify_generated(self.definitions, self.generated)

    def test_producer_versions_recorded_without_enforcement(self):
        packages = {"numpy": "test-numpy", "onnx": "test-onnx", "protobuf": "test-protobuf"}
        with patch("create_cases_from_json.importlib.metadata.version", side_effect=packages.__getitem__):
            self.assertEqual(identity(self.definitions)["producer_packages"], packages)

    def test_changed_producer_versions_replace_cases_in_place(self):
        positive, original = check_generated(self.generated)
        with patch("create_cases_from_json.importlib.metadata.version", return_value="changed-version"):
            with self.assertRaisesRegex(ValueError, "input identity mismatch"):
                verify_generated(self.definitions, self.generated)
            materialize(self.definitions, self.generated)
            verify_generated(self.definitions, self.generated)
        updated, metadata = check_generated(self.generated)
        self.assertEqual(positive, updated)
        self.assertEqual(metadata["producer_packages"], dict.fromkeys(("numpy", "onnx", "protobuf"), "changed-version"))
        self.assertNotEqual(original["input_digest"], metadata["input_digest"])
        self.assertEqual({path.name for path in self.generated.iterdir()}, {"cases", "current.json"})

    def test_package_roundtrip_and_header_closure(self):
        output = self.package()
        self.assertEqual(verify_all(output / "source-kit", output / "cases", output / "fixture"), "test-revision")
        self.assertFalse((output / "source-kit/include").exists())
        self.assertFalse((output / "source-kit/CONTRACT.md").exists())
        self.assertTrue((output / "source-kit/runner/ort_1_24_4/onnxruntime_ep_c_api.h").is_file())
        self.assertFalse((output / "fixture/include").exists())
        self.assertNotIn("source_header_api", verify(output / "source-kit", "source-kit"))
        self.assertNotIn("source_header_api", verify(output / "fixture", "fixture"))
        self.assertFalse(list((output / "source-kit").rglob("*.dll")))
        self.assertFalse(list((output / "source-kit").rglob("*.exe")))
        with zipfile.ZipFile(output / "cases/cases.zip") as canonical:
            identities = {entry["id"] for entry in json.loads(canonical.read("artifact.json"))["cases"]}
            self.assertFalse(any("wrong-output" in name for name in canonical.namelist()))
        with zipfile.ZipFile(output / "cases/negative-fixtures.zip") as negative:
            self.assertIn("cases/wrong-output/case.json", negative.namelist())
            profile = json.loads(negative.read("profiles/plugin.json"))
        self.assertTrue(set(profile["skips"]).issubset(identities))
        self.assertTrue(all(not identity.startswith("case-") for identity in profile["skips"]))
        self.assertEqual(
            check_generated(self.generated)[1]["files"],
            json.loads((output / "cases/generation.json").read_text())["files"],
        )

    def test_package_cannot_overwrite(self):
        output = self.package()
        with self.assertRaisesRegex(ValueError, "immutable"):
            create(
                self.generated,
                self.root / "onnxruntime.dll",
                self.root / "example_plugin_ep.dll",
                output,
                "test-revision",
                self.root / "runner.exe",
            )

    def test_packaged_tools_stage_without_checkout_headers(self):
        output = self.package()
        staged = self.root / "staged"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(output / "source-kit/tools/ci/package_artifacts.py"),
                "stage",
                "--source",
                str(output / "source-kit"),
                "--cases",
                str(output / "cases"),
                "--fixture",
                str(output / "fixture"),
                "--runner",
                str(self.root / "runner.exe"),
                "--output",
                str(staged),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        metadata = json.loads((staged / "prepared.json").read_text(encoding="utf-8"))
        self.assertIn("runner/CMakeLists.txt", metadata["source_hashes"])
        self.assertIn("runner/main.cc", metadata["source_hashes"])
        self.assertNotIn("CMakeLists.txt", metadata["source_hashes"])
        self.assertFalse(any(name.startswith("include/") for name in metadata["source_hashes"]))

    def test_package_tamper_rejected(self):
        output = self.package()
        (output / "fixture/onnxruntime.dll").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hashes"):
            verify(output / "fixture", "fixture")

    def test_package_missing_dependency_rejected(self):
        output = self.package()
        (output / "fixture/example_plugin_ep.dll").unlink()
        with self.assertRaisesRegex(ValueError, "closure"):
            verify(output / "fixture", "fixture")

    def test_package_missing_vendored_header_rejected(self):
        output = self.package()
        (output / "source-kit/runner/ort_1_24_4/onnxruntime_cxx_api.h").unlink()
        with self.assertRaisesRegex(ValueError, "closure"):
            verify(output / "source-kit", "source-kit")

    def test_package_revision_mismatch_rejected(self):
        output = self.package()
        with self.assertRaisesRegex(ValueError, "revision"):
            verify_all(output / "source-kit", output / "cases", output / "fixture", "other-revision")

    def test_package_unsafe_path_rejected(self):
        output = self.package()
        path = output / "fixture/artifact.json"
        metadata = json.loads(path.read_text())
        metadata["files"]["../outside"] = "bad"
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            verify(output / "fixture", "fixture")

    def test_package_compatibility_mismatch_rejected(self):
        output = self.package()
        fixture = output / "fixture"
        seal(fixture, "fixture", "test-revision", ort_version="bad", minimum_runtime_api=24)
        with self.assertRaisesRegex(ValueError, "compatibility"):
            verify_all(output / "source-kit", output / "cases", fixture)


if __name__ == "__main__":
    unittest.main()
