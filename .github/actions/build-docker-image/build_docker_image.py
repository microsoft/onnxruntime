# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Resolve, build, and cache a Docker image for the current runner."""

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

ACTION_DIR = Path(__file__).resolve().parent
REPO_ROOT = ACTION_DIR.parents[2]
sys.path.insert(0, str(ACTION_DIR))
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci_build"))
resolver = importlib.import_module("resolve_docker_base_image")
build_checksum = importlib.import_module("hash_build_context").build_checksum


def parse_build_args(arguments: list[str]) -> list[str]:
    args = iter(arguments)
    build_args = []
    seen = {"BUILD_UID"}
    for token in args:
        if token == "--build-arg":
            value = next(args, "")
        elif token.startswith("--build-arg="):
            value = token.removeprefix("--build-arg=")
        else:
            raise ValueError(f"Expected --build-arg NAME=value, got {token!r}")

        name, equals, _ = value.partition("=")
        if not equals or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) or "\n" in value or "\r" in value:
            raise ValueError(f"Expected explicit build argument NAME=value, got {value!r}")
        if name in seen:
            raise ValueError(f"Duplicate or reserved build argument: {name}")
        seen.add(name)
        build_args.append(value)
    return build_args


def get_runner_uid() -> str:
    if not hasattr(os, "getuid"):
        raise RuntimeError("The build-docker-image action requires a Linux runner.")
    return str(os.getuid())


def run_docker(*args: str, **kwargs) -> subprocess.CompletedProcess:
    check = kwargs.pop("check", False)
    return subprocess.run(["docker", *args], check=check, **kwargs)


def stage_dependency_manifest(context: Path, workspace: Path) -> None:
    destination = context / "scripts" / "deps.txt"
    source = workspace / "cmake" / "deps.txt"
    if not destination.exists() and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        print(f"Copied {source} to {destination}")


def write_output(name: str, value: str) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"{name}={value}\n")


def build_image() -> None:
    dockerfile = Path(os.environ["DOCKERFILE"])
    context = dockerfile.parent
    workspace = Path(os.environ["GITHUB_WORKSPACE"])
    image_name = os.environ["IMAGE_NAME"]
    registry, _, repository = image_name.partition("/")
    if registry != "ghcr.io" or not re.fullmatch(r"[a-z0-9]+(?:(?:[._/]|__|-+)[a-z0-9]+)*", repository):
        raise ValueError(f"image-name must be an untagged ghcr.io repository: {image_name!r}")

    raw_build_args = os.environ.get("BUILD_ARGS", "")
    resolved_args = resolver.resolve_build_args(
        dockerfile,
        raw_build_args,
        os.environ.get("BASE_IMAGE_FAMILY", ""),
    )
    build_args = parse_build_args(resolved_args)
    uid = get_runner_uid()
    build_args.append(f"BUILD_UID={uid}")

    print(f"Dockerfile path: {dockerfile}")
    print(f"Derived context path: {context}")
    print(f"Building image for runner UID: {uid}")

    logged_in_ghcr = False
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("::warning::GITHUB_TOKEN needed but not found.")
    else:
        login = run_docker(
            "login",
            "ghcr.io",
            "-u",
            os.environ.get("GITHUB_ACTOR", ""),
            "--password-stdin",
            input=token,
            text=True,
        )
        if login.returncode == 0:
            logged_in_ghcr = True
        else:
            print("::warning::GHCR login failed.")

    try:
        stage_dependency_manifest(context, workspace)
        checksum = build_checksum(dockerfile, build_args)
        full_image_name = f"{image_name}:sha256-{checksum}"
        print(f"Full image name: {full_image_name}")
        write_output("full-image-name", full_image_name)

        force_rebuild = os.environ.get("FORCE_REBUILD", "false") == "true"
        cache_hit = False
        if not force_rebuild and run_docker("pull", full_image_name).returncode == 0:
            print(f"Cache hit: pulled {full_image_name}; skipping build.")
            cache_hit = True
        else:
            print(f"Building {full_image_name} (force-rebuild={str(force_rebuild).lower()}).")
            build_command = ["build"]
            if force_rebuild:
                build_command.append("--no-cache")
            for argument in build_args:
                build_command.extend(["--build-arg", argument])
            build_command.extend(["-t", full_image_name, "-f", str(dockerfile), str(context)])
            run_docker(*build_command, check=True)
            tag = run_docker("tag", full_image_name, f"{image_name}:latest")
            if tag.returncode != 0:
                print(f"::warning::Failed to apply local tag {image_name}:latest")
        write_output("cache-hit", str(cache_hit).lower())

        image_uid = run_docker(
            "run",
            "--rm",
            "--entrypoint",
            "id",
            full_image_name,
            "-u",
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        ).stdout.strip()
        print(f"Image UID: {image_uid}; runner UID: {uid}")
        if image_uid != uid:
            raise ValueError(
                f"Image UID {image_uid} does not match runner UID {uid}; "
                "containers cannot write to the mounted workspace."
            )
    finally:
        if logged_in_ghcr:
            logout = run_docker("logout", "ghcr.io")
            if logout.returncode != 0:
                print("::warning::GHCR logout failed.")


def main() -> int:
    try:
        build_image()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
