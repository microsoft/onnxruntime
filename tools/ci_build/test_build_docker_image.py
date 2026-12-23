# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/build-docker-image/action.yml").read_text(encoding="utf-8"))
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/publish_ci_docker_images.yml").read_text(encoding="utf-8"))
BASH = shutil.which("bash")
BUILD_SCRIPT = ROOT / ".github/actions/build-docker-image/build_docker_image.py"
BUILD_SPEC = importlib.util.spec_from_file_location("build_docker_image", BUILD_SCRIPT)
BUILD_ACTION = importlib.util.module_from_spec(BUILD_SPEC)
BUILD_SPEC.loader.exec_module(BUILD_ACTION)
DOCKER_STUB = """
id() { echo "$RUNNER_UID"; }
docker() {
  printf '%s\\n' "$*" >> "$DOCKER_LOG"
  case "$1" in
    pull) return "$PULL_STATUS" ;;
    login) cat > /dev/null ;;
    run) echo "$IMAGE_UID" ;;
  esac
}
"""


def runner_arch(runs_on):
    labels = [runs_on] if isinstance(runs_on, str) else runs_on
    return "arm64" if any("arm64" in label for label in labels) else "x64"


def runner_pool(runs_on):
    labels = [runs_on] if isinstance(runs_on, str) else runs_on
    return tuple(sorted(labels))


class TestPublishingWorkflow(unittest.TestCase):
    def test_publisher_covers_ci_image_variants_with_read_only_tokens(self):
        prefix = "tools/ci_build/github/linux/docker/"
        publish = WORKFLOW["jobs"]["publish"]
        variants = {
            (
                prefix + row["dockerfile"],
                row["image"],
                row.get("family", ""),
                row.get("build-args", ""),
                runner_arch(row["runner"]),
                runner_pool(row["runner"]),
            )
            for row in publish["strategy"]["matrix"]["include"]
        }
        consumed = set()
        for path in (ROOT / ".github/workflows").glob("*.yml"):
            if path.name == "publish_ci_docker_images.yml":
                continue
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            for job in workflow.get("jobs", {}).values():
                permissions = job.get("permissions", workflow.get("permissions", {}))
                if job.get("uses") == "./.github/workflows/reusable_linux_build.yml":
                    inputs = job["with"]
                    consumed.add(
                        (
                            inputs["dockerfile_path"],
                            inputs["docker_image_repo"],
                            inputs.get("base_image_family", ""),
                            inputs.get("docker_build_args", ""),
                            runner_arch(inputs["pool_name"]),
                            runner_pool(inputs["pool_name"]),
                        )
                    )
                    self.assertEqual(permissions["packages"], "read", path.name)
                for step in job.get("steps", []):
                    if step.get("uses") != "./.github/actions/build-docker-image":
                        continue
                    self.assertEqual(permissions["packages"], "read", path.name)
                    inputs = step["with"]
                    if "${{" in inputs["image-name"]:
                        continue
                    consumed.add(
                        (
                            inputs["dockerfile"].removeprefix("${{ github.workspace }}/"),
                            inputs["image-name"].removeprefix("ghcr.io/microsoft/onnxruntime/"),
                            inputs.get("base-image-family", ""),
                            inputs.get("build-args", ""),
                            runner_arch(job["runs-on"]),
                            runner_pool(job["runs-on"]),
                        )
                    )
        self.assertEqual(variants, consumed)
        self.assertEqual(set(WORKFLOW.get("on", WORKFLOW.get(True))), {"push", "schedule", "workflow_dispatch"})
        self.assertIn("github.repository == 'microsoft/onnxruntime'", publish["if"])
        self.assertIn("github.ref_protected", publish["if"])
        self.assertEqual(publish["steps"][1]["with"]["force-rebuild"], "true")


class TestBuildDockerImage(unittest.TestCase):
    def run_script(self, script, directory, **overrides):
        root = Path(directory)
        env = {
            **os.environ,
            "GITHUB_WORKSPACE": root.as_posix(),
            "GITHUB_ACTION_PATH": (ROOT / ".github/actions/build-docker-image").as_posix(),
            "GITHUB_OUTPUT": (root / "output").as_posix(),
            "RUNNER_TEMP": root.as_posix(),
            "DOCKER_LOG": (root / "docker.log").as_posix(),
            "DOCKERFILE": (root / "Dockerfile").as_posix(),
            "IMAGE_NAME": "ghcr.io/example/ci-image",
            "BUILD_ARGS": "",
            "GITHUB_TOKEN": "",
            "PULL_STATUS": "1",
            "RUNNER_UID": "1001",
            "IMAGE_UID": "1001",
            "FORCE_REBUILD": "false",
            **overrides,
        }
        return subprocess.run(
            [BASH, "--noprofile", "--norc", "-c", DOCKER_STUB + script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def run_action(self, directory, **overrides):
        root = Path(directory)
        env = {
            **os.environ,
            "GITHUB_WORKSPACE": root.as_posix(),
            "GITHUB_OUTPUT": (root / "output").as_posix(),
            "DOCKER_LOG": (root / "docker.log").as_posix(),
            "DOCKERFILE": (root / "Dockerfile").as_posix(),
            "IMAGE_NAME": "ghcr.io/example/ci-image",
            "BASE_IMAGE_FAMILY": "",
            "BUILD_ARGS": "",
            "GITHUB_TOKEN": "",
            "PULL_STATUS": "1",
            "RUNNER_UID": "1001",
            "IMAGE_UID": "1001",
            "FORCE_REBUILD": "false",
            **overrides,
        }
        commands = []

        def fake_run(command, **kwargs):
            command = [str(argument) for argument in command]
            commands.append(command)
            with (root / "docker.log").open("a", encoding="utf-8") as log:
                log.write(" ".join(command[1:]) + "\n")
            if command[1] == "pull":
                return subprocess.CompletedProcess(command, int(env["PULL_STATUS"]))
            if command[1] == "run":
                return subprocess.CompletedProcess(command, 0, stdout=env["IMAGE_UID"] + "\n")
            return subprocess.CompletedProcess(command, 0)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch.dict(os.environ, env),
            patch.object(BUILD_ACTION, "get_runner_uid", return_value=env["RUNNER_UID"]),
            patch.object(BUILD_ACTION.subprocess, "run", side_effect=fake_run),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            returncode = BUILD_ACTION.main()
        return subprocess.CompletedProcess([], returncode, stdout.getvalue(), stderr.getvalue()), commands

    def test_build_action_never_pushes_on_pr_or_main(self):
        for ref, event, pull_status in (
            ("refs/pull/42/merge", "pull_request", "1"),
            ("refs/heads/main", "push", "1"),
            ("refs/heads/main", "push", "0"),
        ):
            with self.subTest(ref=ref, pull_status=pull_status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result, commands = self.run_action(
                    directory,
                    GITHUB_REF=ref,
                    GITHUB_EVENT_NAME=event,
                    PULL_STATUS=pull_status,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(any(command[1] == "push" for command in commands))
                self.assertEqual(any(command[1] == "build" for command in commands), pull_status == "1")
                outputs = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                self.assertEqual(outputs["cache-hit"], "true" if pull_status == "0" else "false")
                if pull_status == "1":
                    build_command = next(command for command in commands if command[1] == "build")
                    self.assertIn("BUILD_UID=1001", build_command)

    def test_build_action_rejects_invalid_image_repositories(self):
        for image_name in (
            "ghcr.example/owner/image",
            "ghcr.io/",
            "ghcr.io/owner/image:latest",
            "ghcr.io/owner/\nimage",
        ):
            with self.subTest(image_name=image_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result, commands = self.run_action(directory, IMAGE_NAME=image_name)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("image-name must be an untagged ghcr.io repository", result.stdout)
                self.assertFalse(commands)
                self.assertFalse((root / "output").exists())

    def test_build_action_rejects_image_uid_mismatch(self):
        for pull_status in ("0", "1"):
            with self.subTest(pull_status=pull_status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result, _ = self.run_action(directory, PULL_STATUS=pull_status, IMAGE_UID="1000")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("::error::Image UID 1000 does not match runner UID 1001", result.stdout)

    def test_uid_changes_cache_tag_and_build_user(self):
        image_refs = []
        for uid in ("1000", "1001"):
            with self.subTest(uid=uid), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result, commands = self.run_action(
                    directory,
                    PULL_STATUS="0",
                    RUNNER_UID=uid,
                    IMAGE_UID=uid,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                pull_command = next(command for command in commands if command[1] == "pull")
                image_refs.append(pull_command[2])
        self.assertNotEqual(*image_refs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result, commands = self.run_action(directory, RUNNER_UID="1000", IMAGE_UID="1000")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            build_command = next(command for command in commands if command[1] == "build")
            self.assertIn("BUILD_UID=1000", build_command)

    def test_dependency_manifest_changes_cache_tag(self):
        image_refs = []
        for dependency_pin in ("protobuf;v1", "protobuf;v2"):
            with self.subTest(dependency_pin=dependency_pin), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                (root / "cmake").mkdir()
                (root / "cmake/deps.txt").write_text(dependency_pin + "\n", encoding="utf-8")
                result, _ = self.run_action(directory, PULL_STATUS="0")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                output = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                image_refs.append(output["full-image-name"])
                self.assertEqual((root / "scripts/deps.txt").read_text(encoding="utf-8"), dependency_pin + "\n")
        self.assertNotEqual(*image_refs)

    def test_build_args_keep_explicit_values_and_order(self):
        image_refs = []
        for build_args in (
            '--build-arg LABEL="two words" --build-arg=EMPTY=',
            "--build-arg LABEL=two --build-arg=EMPTY=",
        ):
            with self.subTest(build_args=build_args), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result, commands = self.run_action(directory, BUILD_ARGS=build_args)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                output = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                image_refs.append(output["full-image-name"])
                build_command = next(command for command in commands if command[1] == "build")
                value = "two words" if '"two words"' in build_args else "two"
                build_args_index = build_command.index("--build-arg")
                self.assertEqual(
                    build_command[build_args_index : build_args_index + 6],
                    ["--build-arg", f"LABEL={value}", "--build-arg", "EMPTY=", "--build-arg", "BUILD_UID=1001"],
                )
        self.assertNotEqual(*image_refs)

    def test_base_image_family_is_resolved_for_build(self):
        family = next(iter(BUILD_ACTION.resolver.load_manifest()["images"]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result, commands = self.run_action(directory, BASE_IMAGE_FAMILY=family)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            build_command = next(command for command in commands if command[1] == "build")
            self.assertIn("BASEIMAGE=ghcr.io/", build_command[build_command.index("--build-arg") + 1])

    def test_ghcr_login_is_logged_out_after_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result, commands = self.run_action(directory, GITHUB_ACTOR="example", GITHUB_TOKEN="test-only-placeholder")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            command_names = [command[1] for command in commands]
            self.assertLess(command_names.index("login"), command_names.index("build"))
            self.assertGreater(command_names.index("logout"), command_names.index("run"))

    def test_rejects_build_args_with_ambiguous_values(self):
        for build_args in ("--build-arg NAME", "--build-arg NAME=1 --build-arg=NAME=2", "--build-arg BUILD_UID=55"):
            with self.subTest(build_args=build_args), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result, commands = self.run_action(directory, BUILD_ARGS=build_args)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(commands)

    @unittest.skipUnless(sys.platform == "linux", "Requires Linux filesystem metadata")
    def test_build_context_hash_includes_modes_and_links(self):
        helper = ROOT / ".github/actions/build-docker-image/hash_build_context.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dockerfile = root / "Dockerfile"
            dockerfile.write_text("FROM scratch\n", encoding="utf-8")
            script = root / "install.sh"
            script.write_text("#!/bin/sh\n", encoding="utf-8")
            script.chmod(0o644)
            (root / "same-contents.sh").write_bytes(script.read_bytes())
            link = root / "link.sh"
            link.symlink_to(script.name)

            def checksum():
                return subprocess.check_output([sys.executable, helper, dockerfile], text=True)

            before = checksum()
            script.chmod(0o755)
            after_chmod = checksum()
            self.assertNotEqual(before, after_chmod)
            link.unlink()
            link.symlink_to("same-contents.sh")
            self.assertNotEqual(after_chmod, checksum())

    def test_force_rebuild_skips_registry_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result, commands = self.run_action(directory, FORCE_REBUILD="true", PULL_STATUS="0")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(any(command[1] == "pull" for command in commands))
            build_command = next(command for command in commands if command[1] == "build")
            self.assertEqual(build_command[2], "--no-cache")

    @unittest.skipUnless(BASH, "Bash is required to exercise the publisher workflow")
    def test_publisher_pushes_and_logs_out(self):
        script = WORKFLOW["jobs"]["publish"]["steps"][-1]["run"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.run_script(
                script,
                directory,
                IMAGE="ghcr.io/example/ci-image:sha256-test",
                GITHUB_ACTOR="example",
                GITHUB_TOKEN="test-only-placeholder",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = (root / "docker.log").read_text(encoding="utf-8")
            self.assertIn("push ghcr.io/example/ci-image:sha256-test", commands)
            self.assertIn("logout ghcr.io", commands)


if __name__ == "__main__":
    unittest.main()
