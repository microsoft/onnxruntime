# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Create portable operator cases from JSON definitions."""

import argparse
import json
import math
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper


def validate_fields(value: Any, required: Iterable[str], optional: Iterable[str] = ()) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"Expected a definition object, got {type(value).__name__}")
    required_fields = set(required)
    missing = required_fields - value.keys()
    unsupported = value.keys() - required_fields - set(optional)
    details: list[str] = []
    if missing:
        details.append(f"missing: {', '.join(sorted(missing))}")
    if unsupported:
        details.append(f"unsupported: {', '.join(sorted(unsupported))}")
    if details:
        raise ValueError(f"Invalid definition fields: {'; '.join(details)}")


def case_directory_name(identity: Any) -> str:
    # The operator may not look like opset<version>, so that splitting an ID at its dots from the right is unambiguous.
    if not isinstance(identity, str) or not re.fullmatch(
        r"(?:[A-Za-z0-9_-]+\.)+(?!opset[0-9]+\.)[A-Za-z0-9_]+\.opset[1-9][0-9]*\.[A-Za-z0-9_]+", identity
    ):
        raise ValueError(
            "Invalid case ID: expected <domain>.<operator>.opset<version>.<variant> using portable ASCII "
            "components, an operator not of the form opset<version>, and an alphanumeric/underscore variant"
        )
    return f"case-{identity}"


def tensor(definition: Any, allow_initializer: bool = False) -> onnx.TensorProto:
    validate_fields(definition, ("name", "shape", "values"), ("initializer",) if allow_initializer else ())
    shape = definition["shape"]
    if (
        not isinstance(definition["name"], str)
        or not definition["name"]
        or not isinstance(shape, list)
        or any(type(dim) is not int or dim < 0 for dim in shape)
    ):
        raise ValueError("Invalid tensor name or shape")
    if "initializer" in definition and type(definition["initializer"]) is not bool:
        raise ValueError("Initializer flag must be boolean")
    if not isinstance(definition["values"], list) or any(
        type(value) not in (int, float) for value in definition["values"]
    ):
        raise ValueError("Tensor values must be a flat numeric array")
    values = np.asarray(definition["values"], dtype=np.float32)
    if values.size != math.prod(shape) or not np.isfinite(values).all():
        raise ValueError("Invalid float32 tensor values")
    return onnx.numpy_helper.from_array(values.reshape(shape), name=definition["name"])


def value_info(value: onnx.TensorProto) -> onnx.ValueInfoProto:
    return onnx.helper.make_tensor_value_info(value.name, value.data_type, list(value.dims))


def migrated_from(case: dict[str, Any]) -> dict[str, dict[str, str]]:
    if "migrated_from" not in case:
        return {}
    origin = case["migrated_from"]
    validate_fields(origin, ("suite", "test"))
    if any(not isinstance(origin[key], str) or not origin[key] for key in ("suite", "test")):
        raise ValueError("Invalid migrated_from: suite and test must be nonempty strings")
    return {"migrated_from": {"suite": origin["suite"], "test": origin["test"]}}


# ORT runs the layout transformer only when the model imports ai.onnx at a version the transformer supports, and
# without it, EPs that prefer the NHWC layout (such as WebGPU) are not offered the graph at all. A model whose only node
# is in another domain gets this import so that such EPs can still take the node. The version doesn't affect a model
# with no ai.onnx nodes; it only has to stay in the transformer's supported range, whose minimum is 7 and whose maximum
# grows with ONNX upgrades. 21 is well inside that range for every runtime the cases target, so it needs no updates.
ONNX_OPSET_FOR_OTHER_DOMAINS = 21

# The OpTester float32 inference defaults, used for any comparison field a definition omits.
DEFAULT_COMPARISON: dict[str, float | bool] = {"atol": 1e-5, "rtol": 1e-4, "nan_equal": True}


def latest_known_opset(domain: str) -> int | None:
    """Returns the newest opset of a domain that the installed onnx knows, or None for a domain it doesn't know."""
    versions = [version for known_domain, version in onnx.helper.OP_SET_ID_VERSION_MAP if known_domain == domain]
    return max(versions, default=None)


def comparison_policy(case: dict[str, Any]) -> dict[str, float | bool]:
    comparison = case.get("comparison", {})
    validate_fields(comparison, (), ("atol", "rtol", "nan_equal"))
    if "comparison" in case and not comparison:
        raise ValueError("Empty comparison object; omit it to use the defaults")
    if any(
        type(comparison[key]) not in (int, float) or not math.isfinite(comparison[key]) or comparison[key] < 0
        for key in ("atol", "rtol")
        if key in comparison
    ):
        raise ValueError("Invalid comparison tolerance")
    if any(comparison[key] > float.fromhex("0x1.fffffep+127") for key in ("atol", "rtol") if key in comparison):
        raise ValueError("Comparison tolerances must fit float32")
    if "nan_equal" in comparison and type(comparison["nan_equal"]) is not bool:
        raise ValueError("Invalid NaN policy")
    return {**DEFAULT_COMPARISON, **comparison}


def is_int64(value: Any) -> bool:
    return type(value) is int and -(2**63) <= value < 2**63


def attributes(case: dict[str, Any]) -> list[onnx.AttributeProto]:
    definitions = case.get("attributes", {})
    if not isinstance(definitions, dict) or ("attributes" in case and not definitions):
        raise ValueError("Attributes must be a nonempty object; omit it when there are none")
    result: list[onnx.AttributeProto] = []
    for name in sorted(definitions):
        definition = definitions[name]
        validate_fields(definition, ("type", "value"))
        kind, value = definition["type"], definition["value"]
        if not name:
            raise ValueError("Attribute names must be nonempty")
        if kind == "int" and is_int64(value):
            result.append(onnx.AttributeProto(name=name, type=onnx.AttributeProto.INT, i=value))
        elif kind == "ints" and isinstance(value, list) and all(is_int64(item) for item in value):
            result.append(onnx.AttributeProto(name=name, type=onnx.AttributeProto.INTS, ints=value))
        else:
            raise ValueError(f"Invalid attribute '{name}': supported types are int and ints with int64 values")
    return result


def write_cases(cases: list[Any], definitions: Path, destination: Path, identities: set[str]) -> list[str]:
    """Writes the case directories of a definition file's cases, and returns their IDs."""
    written: list[str] = []
    for case in cases:
        validate_fields(
            case,
            ("id", "operator", "opset", "inputs", "outputs"),
            ("domain", "attributes", "comparison", "migrated_from"),
        )
        identity = case["id"]
        directory = case_directory_name(identity)
        if identity.lower() in identities:
            raise ValueError(f"Duplicate case ID (case-insensitive): {identity}")
        identities.add(identity.lower())
        domain = case.get("domain", "")
        if not isinstance(domain, str):
            raise ValueError("Invalid operator domain: expected a string")
        if domain == "ai.onnx":
            domain = ""
        if (
            not isinstance(case["operator"], str)
            or not case["operator"]
            or type(case["opset"]) is not int
            or case["opset"] <= 0
        ):
            raise ValueError("Invalid operator or opset")
        latest_opset = latest_known_opset(domain or "ai.onnx")
        if latest_opset is not None and case["opset"] > latest_opset:
            # The checker would validate the node against older operator versions without failing.
            raise ValueError(
                f"Case {identity} uses {domain or 'ai.onnx'} opset {case['opset']}, but onnx {onnx.__version__} supports "
                f"only up to {latest_opset}. Install onnxruntime/test/ep_op_conformance/tools/requirements.txt."
            )
        prefix = f"{domain or 'ai.onnx'}.{case['operator']}.opset{case['opset']}."
        if not identity.startswith(prefix):
            raise ValueError(f"Case ID {identity} must start with {prefix} to match its node")
        comparison = comparison_policy(case)
        if not isinstance(case["inputs"], list) or not isinstance(case["outputs"], list):
            raise ValueError("Inputs and outputs must be arrays")
        inputs = [tensor(value, allow_initializer=True) for value in case["inputs"]]
        outputs = [tensor(value) for value in case["outputs"]]
        if not outputs or len({value.name for value in [*inputs, *outputs]}) != len(inputs) + len(outputs):
            raise ValueError("Missing outputs or duplicate tensor names")
        initializers = [
            value
            for value, definition in zip(inputs, case["inputs"], strict=True)
            if definition.get("initializer", False)
        ]
        feeds = [
            value
            for value, definition in zip(inputs, case["inputs"], strict=True)
            if not definition.get("initializer", False)
        ]
        node = onnx.helper.make_node(
            case["operator"],
            [value.name for value in inputs],
            [value.name for value in outputs],
            name="node1",
            domain=domain or None,
        )
        node.attribute.extend(attributes(case))
        graph = onnx.helper.make_graph(
            [node],
            identity,
            [value_info(value) for value in feeds],
            [value_info(value) for value in outputs],
            initializer=initializers,
        )
        opset_imports = [onnx.helper.make_opsetid(domain, case["opset"])]
        if domain:
            opset_imports.append(onnx.helper.make_opsetid("", ONNX_OPSET_FOR_OTHER_DOMAINS))
        # IR version 10 at least, since below version 4 initializers must also be graph inputs, and higher if an opset
        # requires it.
        ir_version = max(10, onnx.helper.find_min_ir_version_for(opset_imports, ignore_unknown=True))
        model = onnx.helper.make_model(graph, opset_imports=opset_imports, ir_version=ir_version)
        # The full check includes shape and type inference, so that, for example, a wrong output type is rejected here
        # rather than when a host loads the case.
        onnx.checker.check_model(model, full_check=True)
        files = {"model.onnx": model.SerializeToString(deterministic=True)}
        dataset: dict[str, list[str]] = {"inputs": [], "outputs": []}
        for kind, values in (("inputs", feeds), ("outputs", outputs)):
            for index, value in enumerate(values):
                name = f"test_data_set_0/{kind[:-1]}_{index}.pb"
                files[name] = value.SerializeToString(deterministic=True)
                dataset[kind].append(name)
        manifest = {
            "schema_version": 1,
            "id": identity,
            "model": "model.onnx",
            "required_nodes": ["node1"],
            "datasets": [dataset],
            "comparison": {value.name: comparison for value in outputs},
            "source": {"definition": definitions.name, **migrated_from(case)},
        }
        files["case.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        for relative, contents in files.items():
            target = destination / directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
        written.append(identity)
    return written


def definition_files(inputs: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in inputs:
        if path.is_dir():
            found = sorted(entry for entry in path.glob("*.json") if entry.is_file())
            if not found:
                raise ValueError(f"Definition directory contains no *.json files: {path}")
            files.extend(found)
        else:
            files.append(path)
    if not files:
        raise ValueError("No definition files specified")
    return files


def generate(definitions: Path | Iterable[Path], destination: Path) -> None:
    """Generate cases from one or more definition files or directories into a fresh destination."""
    if destination.exists():
        raise ValueError("Destination already exists; generated cases are immutable")
    inputs = [definitions] if isinstance(definitions, Path) else list(definitions)
    documents: list[tuple[Path, list[Any]]] = []
    for path in definition_files(inputs):
        document = json.loads(path.read_text(encoding="utf-8"))
        validate_fields(document, ("cases",))
        if not isinstance(document["cases"], list) or not document["cases"]:
            raise ValueError(f"Empty or invalid case set in {path.name}")
        documents.append((path, document["cases"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ep-op-conformance-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "cases"
        staging.mkdir()
        identities: set[str] = set()
        case_ids: list[str] = []
        for path, cases in documents:
            case_ids.extend(write_cases(cases, path, staging, identities))
        # The cases manifest lets consumers check that every generated case arrived.
        cases_manifest = {"schema_version": 1, "case_ids": sorted(case_ids)}
        (staging / "cases.json").write_text(json.dumps(cases_manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create ONNX models, tensor datasets and case manifests from JSON definitions."
    )
    parser.add_argument(
        "--definitions",
        required=True,
        type=Path,
        nargs="+",
        help="JSON definition files, or directories whose *.json files are read in sorted order.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output directory for generated cases.")
    arguments = parser.parse_args()

    generate(arguments.definitions, arguments.output)
