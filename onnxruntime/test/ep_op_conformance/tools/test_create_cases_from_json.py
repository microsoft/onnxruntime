# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import onnx
import onnx.numpy_helper
from create_cases_from_json import (
    case_directory_name,
    generate,
    validate_fields,
)

ROOT = Path(__file__).resolve().parents[1]
# Fixture definitions, by file name, that the tests vary: two Mul cases and one Add case. They are independent of the
# checked-in definitions, which change as tests migrate.
BASIC_DEFINITIONS = {
    "ai.onnx.Mul.json": [
        {
            "id": "ai.onnx.Mul.opset14.float32_scalar",
            "operator": "Mul",
            "opset": 14,
            "inputs": [{"name": "A", "shape": [], "values": [2]}, {"name": "B", "shape": [], "values": [3]}],
            "outputs": [{"name": "Y", "shape": [], "values": [6]}],
            "comparison": {"atol": 0.00001, "rtol": 0.0001, "nan_equal": True},
        },
        {
            "id": "ai.onnx.Mul.opset14.float32_initializer",
            "operator": "Mul",
            "opset": 14,
            "inputs": [
                {"name": "A", "shape": [3], "values": [1, 2, 3]},
                {"name": "B", "shape": [3], "values": [2, 4, 6], "initializer": True},
            ],
            "outputs": [{"name": "Y", "shape": [3], "values": [2, 8, 18]}],
            "comparison": {"atol": 0, "rtol": 0, "nan_equal": True},
        },
    ],
    "ai.onnx.Add.json": [
        {
            "id": "ai.onnx.Add.opset14.float32_broadcast",
            "operator": "Add",
            "opset": 14,
            "inputs": [
                {"name": "A", "shape": [2, 2], "values": [1, 2, 3, 4]},
                {"name": "B", "shape": [2], "values": [10, 20]},
            ],
            "outputs": [{"name": "Y", "shape": [2, 2], "values": [11, 22, 13, 24]}],
            "comparison": {"atol": 0.00001, "rtol": 0.0001, "nan_equal": True},
        }
    ],
}


def write_basic_definitions(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, cases in BASIC_DEFINITIONS.items():
        path = directory / name
        path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
        paths.append(path)
    return paths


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
            "ai.onnx.opset13.opset1.basic",
        ):
            with self.subTest(identity=case_id), self.assertRaisesRegex(ValueError, "Invalid case ID"):
                case_directory_name(case_id)


class GenerationTest(unittest.TestCase):
    def test_fresh_output_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = ROOT / "tools/create_cases_from_json.py"
            definitions = write_basic_definitions(root / "definitions")
            arguments = [sys.executable, "-B", str(script), "--definitions", *map(str, definitions)]
            generated = root / "cases"
            subprocess.run([*arguments, "--output", str(generated)], check=True, capture_output=True)
            self.assertEqual(len(list(generated.glob("*/case.json"))), 3)
            self.assertEqual(
                {path.name for path in root.iterdir()},
                {"cases", "definitions"},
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
        cases = [case for definitions in BASIC_DEFINITIONS.values() for case in definitions]
        self.definitions.write_text(json.dumps({"cases": cases}))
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
        # A model with no ai.onnx node still imports ai.onnx, so that EPs that prefer NHWC are offered it.
        self.assertEqual(
            [(entry.domain, entry.version) for entry in model.opset_import], [("com.example", 3), ("", 21)]
        )

    def test_ir_version_covers_opset(self):
        document = json.loads(self.definitions.read_text())
        base = document["cases"][0]
        cases = []
        for opset in (14, 23):
            case = dict(base, opset=opset, id=f"ai.onnx.{base['operator']}.opset{opset}.ir_version")
            cases.append(case)
        self.definitions.write_text(json.dumps({"cases": cases}))
        generate(self.definitions, self.destination)
        ir_versions = [
            onnx.load(self.destination / case_directory_name(case["id"]) / "model.onnx").ir_version for case in cases
        ]
        self.assertEqual(ir_versions, [10, 11])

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

    def test_case_id_must_match_node(self):
        original = json.loads(self.definitions.read_text())
        for field, value in (("operator", "Add"), ("opset", 13), ("domain", "com.microsoft")):
            with self.subTest(field=field):
                document = json.loads(json.dumps(original))
                document["cases"][0][field] = value
                self.definitions.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "must start with"):
                    generate(self.definitions, self.destination)
                self.assertFalse(self.destination.exists())

    def test_full_check_rejects_inconsistent_types(self):
        # Shape produces int64, so a float32 output conflicts with type inference.
        shape_case = {
            "id": "ai.onnx.Shape.opset15.float32_output",
            "operator": "Shape",
            "opset": 15,
            "inputs": [{"name": "X", "shape": [2], "values": [1, 2]}],
            "outputs": [{"name": "Y", "shape": [1], "values": [2]}],
        }
        self.definitions.write_text(json.dumps({"cases": [shape_case]}))
        with self.assertRaisesRegex(onnx.shape_inference.InferenceError, "Inferred elem type differs"):
            generate(self.definitions, self.destination)
        self.assertFalse(self.destination.exists())

    def test_opset_newer_than_onnx_rejected(self):
        document = json.loads(self.definitions.read_text())
        latest_opsets = {"": onnx.defs.onnx_opset_version(), "ai.onnx.ml": onnx.defs.onnx_ml_opset_version()}
        for domain, operator in (("", document["cases"][0]["operator"]), ("ai.onnx.ml", "Binarizer")):
            with self.subTest(domain=domain):
                latest = latest_opsets[domain]
                case = dict(document["cases"][0], operator=operator, opset=latest + 1)
                if domain:
                    case["domain"] = domain
                case["id"] = f"{domain or 'ai.onnx'}.{operator}.opset{latest + 1}.newer"
                self.definitions.write_text(json.dumps({"cases": [case]}))
                with self.assertRaisesRegex(ValueError, f"supports only up to {latest}"):
                    generate(self.definitions, self.destination)
                self.assertFalse(self.destination.exists())

    def test_cases_written_before_next_case_is_built(self):
        document = json.loads(self.definitions.read_text())
        original_check = onnx.checker.check_model

        def check_model(model, **kwargs):
            self.assertFalse(self.destination.exists())
            if checker.call_count == 2:
                manifests = list(self.destination.parent.rglob("case.json"))
                self.assertEqual(len(manifests), 1)
                self.assertEqual(json.loads(manifests[0].read_text())["id"], document["cases"][0]["id"])
                self.assertTrue((manifests[0].parent / "model.onnx").is_file())
                self.assertTrue((manifests[0].parent / "test_data_set_0/output_0.pb").is_file())
            original_check(model, **kwargs)

        with patch("create_cases_from_json.onnx.checker.check_model", side_effect=check_model) as checker:
            generate(self.definitions, self.destination)
        self.assertEqual(checker.call_count, len(document["cases"]))
        self.assertEqual(len(list(self.destination.glob("*/case.json"))), len(document["cases"]))
        for path in self.destination.glob("*/case.json"):
            manifest = json.loads(path.read_text())
            self.assertEqual(manifest["source"], {"definition": self.definitions.name})
            self.assertEqual(path.parent.name, f"case-{manifest['id']}")
        self.assertEqual(list(self.destination.parent.iterdir()), [self.destination])

    def test_cases_manifest_lists_generated_ids(self):
        generate(self.definitions, self.destination)
        ids = sorted(json.loads(path.read_text())["id"] for path in self.destination.glob("*/case.json"))
        self.assertEqual(
            json.loads((self.destination / "cases.json").read_text()), {"schema_version": 1, "case_ids": ids}
        )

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

    def test_generation_is_deterministic(self):
        def generated_files(destination):
            generate(self.definitions, destination)
            return {
                path.relative_to(destination): path.read_bytes() for path in destination.rglob("*") if path.is_file()
            }

        self.assertEqual(generated_files(self.root / "first"), generated_files(self.root / "second"))

    def test_unrepresentable_definitions_rejected(self):
        original = json.loads(self.definitions.read_text())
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
                self.definitions.write_text(json.dumps(document))
                with self.assertRaises(ValueError):
                    generate(self.definitions, self.destination)
                self.assertFalse(self.destination.exists())

    def write_definitions(self, path, cases):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
        return path

    def basic_cases(self):
        return json.loads(self.definitions.read_text())["cases"]

    def test_migrated_from_recorded_in_manifest_source(self):
        cases = self.basic_cases()
        cases[0]["migrated_from"] = {"suite": "MathOpTest", "test": "Mul/0"}
        generate(self.write_definitions(self.definitions, cases), self.destination)
        for case in cases:
            manifest = json.loads((self.destination / case_directory_name(case["id"]) / "case.json").read_text())
            expected = {"definition": "basic.json"}
            if "migrated_from" in case:
                expected["migrated_from"] = {"suite": "MathOpTest", "test": "Mul/0"}
            self.assertEqual(manifest["source"], expected)

    def test_invalid_migrated_from_rejected(self):
        for origin in (
            None,
            "MathOpTest.Mul",
            {"suite": "MathOpTest"},
            {"suite": "", "test": "Mul"},
            {"suite": "MathOpTest", "test": 1},
            {"suite": "S", "test": "T", "file": "x.cc"},
        ):
            with self.subTest(origin=origin):
                cases = self.basic_cases()
                cases[0]["migrated_from"] = origin
                with self.assertRaises(ValueError):
                    generate(self.write_definitions(self.definitions, cases), self.destination)
                self.assertFalse(self.destination.exists())

    def test_schema_version_is_an_unknown_field(self):
        self.definitions.write_text(json.dumps({"schema_version": 1, "cases": self.basic_cases()}))
        with self.assertRaisesRegex(ValueError, "unsupported: schema_version"):
            generate(self.definitions, self.destination)

    def test_multiple_files_and_directories_generate_one_case_set(self):
        cases = self.basic_cases()
        directory = self.root / "definitions"
        self.write_definitions(directory / "b.json", [cases[1]])
        self.write_definitions(directory / "a.json", [cases[0]])
        self.write_definitions(directory / "nested" / "ignored.json", [{"invalid": True}])
        (directory / "notes.txt").write_text("not a definition")
        single = self.write_definitions(self.root / "single.json", [cases[2]])
        generate([directory, single], self.destination)
        sources = {
            json.loads(path.read_text())["id"]: json.loads(path.read_text())["source"]["definition"]
            for path in self.destination.glob("*/case.json")
        }
        self.assertEqual(sources, {cases[0]["id"]: "a.json", cases[1]["id"]: "b.json", cases[2]["id"]: "single.json"})

    def test_duplicate_ids_across_files_rejected(self):
        cases = self.basic_cases()
        first = self.write_definitions(self.root / "first.json", [cases[0]])
        duplicate = dict(cases[1], id=cases[0]["id"].upper().replace("OPSET", "opset"))
        second = self.write_definitions(self.root / "second.json", [duplicate])
        with self.assertRaisesRegex(ValueError, "Duplicate case ID"):
            generate([first, second], self.destination)
        self.assertFalse(self.destination.exists())

    def manifest_comparison(self, case):
        return json.loads((self.destination / case_directory_name(case["id"]) / "case.json").read_text())["comparison"]

    def test_comparison_fields_default_independently(self):
        cases = self.basic_cases()[:3]
        del cases[0]["comparison"]
        cases[1]["comparison"] = {"atol": 0}
        cases[2]["comparison"] = {"rtol": 0.5, "nan_equal": False}
        generate(self.write_definitions(self.definitions, cases), self.destination)
        self.assertEqual(self.manifest_comparison(cases[0]), {"Y": {"atol": 1e-5, "rtol": 1e-4, "nan_equal": True}})
        self.assertEqual(self.manifest_comparison(cases[1]), {"Y": {"atol": 0, "rtol": 1e-4, "nan_equal": True}})
        self.assertEqual(self.manifest_comparison(cases[2]), {"Y": {"atol": 1e-5, "rtol": 0.5, "nan_equal": False}})

    def test_empty_comparison_rejected(self):
        cases = self.basic_cases()
        cases[0]["comparison"] = {}
        with self.assertRaisesRegex(ValueError, "Empty comparison"):
            generate(self.write_definitions(self.definitions, cases), self.destination)

    def test_typed_attributes_generate_attribute_protos(self):
        cases = self.basic_cases()[:1]
        cases[0].update(
            id="ai.onnx.Transpose.opset7.attributes",
            operator="Transpose",
            opset=7,
            inputs=[{"name": "X", "shape": [1, 2], "values": [1, 2]}],
            outputs=[{"name": "Y", "shape": [2, 1], "values": [1, 2]}],
            attributes={"perm": {"type": "ints", "value": [1, 0]}},
        )
        generate(self.write_definitions(self.definitions, cases), self.destination)
        model = onnx.load(self.destination / case_directory_name(cases[0]["id"]) / "model.onnx")
        attribute = model.graph.node[0].attribute[0]
        self.assertEqual(
            (attribute.name, attribute.type, list(attribute.ints)), ("perm", onnx.AttributeProto.INTS, [1, 0])
        )

        shutil.rmtree(self.destination)
        cases[0].update(
            id="ai.onnx.Softmax.opset7.attributes",
            operator="Softmax",
            inputs=[{"name": "X", "shape": [1, 2], "values": [0, 0]}],
            outputs=[{"name": "Y", "shape": [1, 2], "values": [0.5, 0.5]}],
            attributes={"axis": {"type": "int", "value": -1}},
        )
        generate(self.write_definitions(self.definitions, cases), self.destination)
        model = onnx.load(self.destination / case_directory_name(cases[0]["id"]) / "model.onnx")
        attribute = model.graph.node[0].attribute[0]
        self.assertEqual((attribute.name, attribute.type, attribute.i), ("axis", onnx.AttributeProto.INT, -1))

    def test_invalid_attributes_rejected(self):
        for definitions in (
            {},
            [],
            {"axis": {"type": "int", "value": 1.0}},
            {"axis": {"type": "int", "value": True}},
            {"axis": {"type": "int", "value": 2**63}},
            {"axis": {"type": "float", "value": 1.0}},
            {"axis": {"value": 1}},
            {"perm": {"type": "ints", "value": [1, "0"]}},
            {"perm": {"type": "ints", "value": 1}},
            {"": {"type": "int", "value": 1}},
        ):
            with self.subTest(attributes=definitions):
                cases = self.basic_cases()
                cases[0]["attributes"] = definitions
                with self.assertRaises(ValueError):
                    generate(self.write_definitions(self.definitions, cases), self.destination)
                self.assertFalse(self.destination.exists())

    def test_empty_directory_rejected(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "no \\*.json files"):
            generate([empty], self.destination)
        self.assertFalse(self.destination.exists())

    def test_directory_cli(self):
        directory = self.root / "definitions"
        cases = self.basic_cases()
        self.write_definitions(directory / "a.json", cases[:2])
        extra = self.write_definitions(self.root / "extra.json", cases[2:])
        script = ROOT / "tools/create_cases_from_json.py"
        command = [sys.executable, "-B", str(script), "--definitions", str(directory), str(extra)]
        subprocess.run([*command, "--output", str(self.destination)], check=True, capture_output=True)
        self.assertEqual(len(list(self.destination.glob("*/case.json"))), len(cases))

    def test_exporter_golden_definition_generates_exact_float32_values(self):
        # The C++ exporter test checks that it writes this same file.
        golden = ROOT.parent / "testdata/ep_op_conformance/exporter_golden.json"
        generate(golden, self.destination)
        case = self.destination / "case-ai.onnx.Concat.opset13.exporter_golden"
        manifest = json.loads((case / "case.json").read_text())
        self.assertEqual(
            manifest["source"],
            {
                "definition": "exporter_golden.json",
                "migrated_from": {"suite": "EpOpConformanceExportTest", "test": "MatchesGoldenDefinition"},
            },
        )
        self.assertEqual(manifest["comparison"], {"Y": {"atol": 0.0, "rtol": 1e-4, "nan_equal": True}})

        def bits(tensor):
            return onnx.numpy_helper.to_array(tensor).astype("<f4").view("<u4").ravel().tolist()

        self.assertEqual(len(manifest["datasets"][0]["inputs"]), 1)
        self.assertEqual(
            bits(onnx.load_tensor(str(case / manifest["datasets"][0]["inputs"][0]))), [0x80000000, 0x15AE43FD]
        )
        self.assertEqual(
            bits(onnx.load_tensor(str(case / manifest["datasets"][0]["outputs"][0]))),
            [0x80000000, 0x15AE43FD, 0x3FC00000, 0xC0000000],
        )
        model = onnx.load(case / "model.onnx")
        self.assertEqual([initializer.name for initializer in model.graph.initializer], ["B"])
        self.assertEqual(bits(model.graph.initializer[0]), [0x3FC00000, 0xC0000000])
        attribute = model.graph.node[0].attribute[0]
        self.assertEqual((attribute.name, attribute.type, attribute.i), ("axis", onnx.AttributeProto.INT, 0))


if __name__ == "__main__":
    unittest.main()
