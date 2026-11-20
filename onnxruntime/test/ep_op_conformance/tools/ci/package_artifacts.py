# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package CI source/native fixtures using the reusable canonical-case archive tool."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from package_cases import create as package_cases
from package_cases import (
    extract_archive,
    inventory,
    seal,
    verify,
    verify_archive,
    verify_cases_archive,
    write_archive,
    write_json,
)
from package_source_kit import create as create_source_kit

from ci.prepare_bundle import prepare

ROOT = Path(__file__).resolve().parents[2]


def create(generated, runtime, plugin, output, revision, runner):
    if output.exists():
        raise ValueError("Output exists; packages are immutable")
    source = ROOT.parents[2]
    try:
        kit = output / "source-kit"
        create_source_kit(kit, revision)
        common = {
            "ort_version": (source / "VERSION_NUMBER").read_text().strip(),
            "minimum_runtime_api": 24,
        }
        cases = output / "cases"
        cases.mkdir()
        package_cases(
            generated,
            cases / "cases.zip",
            common["ort_version"],
            revision,
            source / "LICENSE",
            source / "ThirdPartyNotices.txt",
        )
        scratch = output / "preparation"
        prepare(runner, runtime, scratch, generated, plugin)
        shutil.rmtree(scratch / "cases/positive")
        negative = scratch / "negative-fixtures"
        negative.mkdir()
        shutil.move(scratch / "cases", negative / "cases")
        shutil.move(scratch / "profiles", negative / "profiles")
        write_archive(negative, cases / "negative-fixtures.zip", "ci-fixtures", revision)
        shutil.rmtree(scratch)
        seal(
            cases,
            "cases",
            revision,
            **common,
        )
        fixture = output / "fixture"
        fixture.mkdir()
        if runtime.name != "onnxruntime.dll" or plugin.name != "example_plugin_ep.dll":
            raise ValueError("Expected matching Windows x64 runtime and example_plugin_ep fixture")
        for binary in (runtime, plugin, runtime.with_name("onnxruntime_providers_shared.dll")):
            if binary in (runtime, plugin) or binary.exists():
                shutil.copy2(binary, fixture / binary.name)
        seal(
            fixture,
            "fixture",
            revision,
            **common,
            host_prerequisite="Windows x64; MSVC 2015-2022 redistributable",
            plugin_runtime_contract="Runtime and example_plugin_ep built together in this source job",
        )
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


def verify_all(source, cases, fixture, revision=None):
    kit = verify(source, "source-kit", revision)
    revision = kit["source_revision"]
    corpus = verify(cases, "cases", revision)
    native = verify(fixture, "fixture", revision)
    for field in ("ort_version", "minimum_runtime_api"):
        if kit[field] != corpus[field] or kit[field] != native[field]:
            raise ValueError(f"Package compatibility metadata mismatch: {field}")
    verify_cases_archive(cases / "cases.zip", revision)
    verify_archive(cases / "negative-fixtures.zip", "ci-fixtures", revision)
    return revision


def stage(source, cases, fixture, runner, output, minimum_runtime=None, revision=None):
    revision = verify_all(source, cases, fixture, revision)
    runtime = minimum_runtime or fixture / "onnxruntime.dll"
    plugin = None if minimum_runtime else fixture / "example_plugin_ep.dll"
    with tempfile.TemporaryDirectory(prefix="ort-conformance-stage-") as temporary:
        root = Path(temporary)
        extract_archive(cases / "cases.zip", root / "canonical", "conformance-cases", revision)
        extract_archive(cases / "negative-fixtures.zip", root / "negative", "ci-fixtures", revision)
        prepare(runner, runtime, output, root / "canonical/cases", plugin)
        if plugin:
            actual = [name for name in inventory(output / "cases") if not name.startswith("positive/")]
            if actual != inventory(root / "negative/cases"):
                raise ValueError("Derived scenario paths differ from the producer package")
            if inventory(output / "profiles") != inventory(root / "negative/profiles"):
                raise ValueError("Derived profiles differ from the producer package")
    metadata = json.loads((output / "prepared.json").read_text(encoding="utf-8"))
    metadata["source_revision"] = revision
    metadata["package_manifests"] = {
        name: json.loads((path / "artifact.json").read_text(encoding="utf-8"))
        for name, path in (("source", source), ("cases", cases), ("fixture", fixture))
    }
    write_json(output / "prepared.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package or verify narrow EP op conformance CI artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("create")
    for name in ("generated", "runtime", "plugin", "output"):
        pack.add_argument(f"--{name}", required=True, type=Path)
    pack.add_argument("--runner", required=True, type=Path)
    pack.add_argument("--revision", required=True)
    for command in ("verify", "stage"):
        command_parser = commands.add_parser(command)
        for name in ("source", "cases", "fixture"):
            command_parser.add_argument(f"--{name}", required=True, type=Path)
        command_parser.add_argument("--revision")
        if command == "stage":
            command_parser.add_argument("--runner", required=True, type=Path)
            command_parser.add_argument("--output", required=True, type=Path)
            command_parser.add_argument("--minimum-runtime", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "create":
        create(
            arguments.generated,
            arguments.runtime,
            arguments.plugin,
            arguments.output,
            arguments.revision,
            arguments.runner,
        )
    else:
        if arguments.command == "stage":
            stage(
                arguments.source,
                arguments.cases,
                arguments.fixture,
                arguments.runner,
                arguments.output,
                arguments.minimum_runtime,
                arguments.revision,
            )
        else:
            verify_all(arguments.source, arguments.cases, arguments.fixture, arguments.revision)
