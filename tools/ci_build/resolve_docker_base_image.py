#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Resolve shared Docker base-image pins before building or calculating cache keys.

With --family alone, stdout is an immutable repository@sha256:digest reference.
With --dockerfile, stdout is one line of shell-quoted Docker build arguments,
preserving supplied arguments and adding the configured BASEIMAGE if needed.
With --build-arg-values, stdout contains one explicit build-argument value per line.
Resolution errors go to stderr with a nonzero exit code and no result on stdout.
"""

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

DOCKER_DIR = Path(__file__).resolve().parent / "github" / "linux" / "docker"
MANIFEST_PATH = DOCKER_DIR / "base-images.json"
# GitHub Actions pulls from the public GHCR mirror; Azure Pipelines pulls the same digests from ACR.
DEFAULT_REGISTRY = "ghcr"


def load_manifest():
    with MANIFEST_PATH.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    for name, registry in manifest["registries"].items():
        if not isinstance(registry, str) or not re.fullmatch(r"[a-z0-9._-]+(/[a-z0-9._-]+)*", registry):
            raise ValueError(f"Invalid registry {name!r}")
    for family, image in manifest["images"].items():
        digest, tag = (image.get(field) for field in ("digest", "tag"))
        if not re.fullmatch(r"[a-z0-9._-]+", family):
            raise ValueError(f"Invalid image family {family!r}")
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid digest for image family {family!r}")
        if not isinstance(tag, str) or not re.fullmatch(r"[\w][\w.-]{0,127}", tag, flags=re.ASCII):
            raise ValueError(f"Invalid tag for image family {family!r}")
    for dockerfile, family in manifest["dockerfile_defaults"].items():
        if family not in manifest["images"]:
            raise ValueError(f"Unknown default image family {family!r} for {dockerfile}")
    return manifest


def resolve_family(family, manifest=None, registry=DEFAULT_REGISTRY):
    if manifest is None:
        manifest = load_manifest()
    if family not in manifest["images"]:
        raise ValueError(f"Unknown Docker base-image family: {family!r}")
    if registry not in manifest["registries"]:
        raise ValueError(f"Unknown Docker base-image registry: {registry!r}")
    return f"{manifest['registries'][registry]}/{family}@{manifest['images'][family]['digest']}"


def resolve_build_args(dockerfile, build_args="", family="", registry=DEFAULT_REGISTRY):
    arguments = shlex.split(build_args)
    base_images = []
    for index, argument in enumerate(arguments):
        if argument == "--build-arg" and index + 1 < len(arguments):
            value = arguments[index + 1]
        elif argument.startswith("--build-arg="):
            value = argument[len("--build-arg=") :]
        else:
            continue
        if value == "BASEIMAGE" or value.startswith("BASEIMAGE="):
            base_images.append(value)
    if len(base_images) > 1:
        raise ValueError("BASEIMAGE must not be specified more than once")
    if base_images:
        if family:
            raise ValueError("Specify either an image family or an explicit BASEIMAGE, not both")
        if not base_images[0].partition("=")[2]:
            raise ValueError("An explicit BASEIMAGE must have a nonempty value")
        return arguments

    manifest = load_manifest()
    if not family:
        try:
            relative = Path(dockerfile).resolve().relative_to(DOCKER_DIR).as_posix()
        except ValueError:
            relative = ""
        family = manifest["dockerfile_defaults"].get(relative, "")
    if family:
        arguments.extend(["--build-arg", f"BASEIMAGE={resolve_family(family, manifest, registry)}"])
    return arguments


def build_arg_values(arguments):
    """Extract explicit KEY=VALUE build args in order for the GitHub Actions Docker build."""
    values = []
    tokens = iter(arguments)
    for token in tokens:
        if token == "--build-arg":
            value = next(tokens, "")
        elif token.startswith("--build-arg="):
            value = token.removeprefix("--build-arg=")
        else:
            raise ValueError(f"Unsupported Docker build option: {token!r}; use --build-arg KEY=VALUE")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+=[^\r\n]*", value):
            raise ValueError("Docker build arguments must be single-line KEY=VALUE pairs")
        values.append(value)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="", help="Image family from base-images.json.")
    parser.add_argument("--dockerfile", help="Dockerfile whose default family should be used.")
    parser.add_argument("--build-args", default="", help="Additional Docker build arguments.")
    parser.add_argument(
        "--build-arg-values", action="store_true", help="With --dockerfile, print one build argument value per line."
    )
    parser.add_argument(
        "--registry",
        default=DEFAULT_REGISTRY,
        help="Registry name from base-images.json. Defaults to the GitHub Actions (GHCR) mirror.",
    )
    args = parser.parse_args()
    if not args.dockerfile and not args.family:
        parser.error("Specify --dockerfile or --family")
    if args.build_arg_values and not args.dockerfile:
        parser.error("--build-arg-values requires --dockerfile")
    try:
        if args.dockerfile:
            arguments = resolve_build_args(args.dockerfile, args.build_args, args.family, args.registry)
            if args.build_arg_values:
                result = "\n".join(build_arg_values(arguments))
            else:
                result = shlex.join(arguments)
                if "\n" in result or "\r" in result:
                    raise ValueError("Resolved Docker arguments must be a single line")
        else:
            result = resolve_family(args.family, registry=args.registry)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    else:
        if args.build_arg_values:
            sys.stdout.buffer.write((result + "\n").encode("utf-8"))
        else:
            print(result)


if __name__ == "__main__":
    main()
