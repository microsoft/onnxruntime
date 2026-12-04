# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/build-docker-image/action.yml").read_text(encoding="utf-8"))
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/publish_ci_docker_images.yml").read_text(encoding="utf-8"))
REUSABLE = yaml.safe_load((ROOT / ".github/workflows/reusable_linux_build.yml").read_text(encoding="utf-8"))
RESTORE = yaml.safe_load((ROOT / ".github/actions/restore-ci-docker-image/action.yml").read_text(encoding="utf-8"))
BASH = shutil.which("bash")
IMAGE = "ghcr.io/microsoft/onnxruntime/ci-image"
DIGEST = "sha256:" + "a" * 64
DOCKER_STUB = """
id() { echo "$RUNNER_UID"; }
docker() {
  printf '%s\\n' "$*" >> "$DOCKER_LOG"
  case "$1" in
    pull) return "$PULL_STATUS" ;;
    push) printf '%s: digest: %s size: 1\\n' "${2##*:}" "$FIXTURE_DIGEST" ;;
    image)
      case "$2" in
        inspect) printf '%s\\n' "$FIXTURE_DIGEST" ;;
        save) printf 'local image archive' ;;
      esac ;;
    login) cat > /dev/null ;;
    run) echo "$IMAGE_UID" ;;
  esac
}
gh() {
  printf '%s\\n' "$*" >> "$GH_LOG"
  case "$1" in
    api) printf '42\\n' ;;
    run)
      [[ -n "$PUBLISHED_DIGEST" ]] || return 1
      printf '%s\\n' "$PUBLISHED_DIGEST" > "${@: -1}/ci-image-digest.txt"
      ;;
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
                    self.assertEqual(permissions["actions"], "read", path.name)
                for step in job.get("steps", []):
                    if step.get("uses") != "./.github/actions/build-docker-image":
                        continue
                    self.assertEqual(permissions["packages"], "read", path.name)
                    self.assertEqual(permissions["actions"], "read", path.name)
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
        self.assertNotIn("id-token", WORKFLOW["permissions"])
        self.assertEqual(publish["steps"][1]["with"]["force-rebuild"], "true")

    def test_split_gpu_jobs_consume_the_build_image_from_the_artifact(self):
        workflows = ("linux_cuda_ci", "linux_cuda_no_cudnn", "linux_cuda_plugin_ci", "linux_tensorrt_ci")
        for name in workflows:
            with self.subTest(workflow=name):
                workflow = yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text(encoding="utf-8"))
                test = next(job for job in workflow["jobs"].values() if "needs" in job)
                build = workflow["jobs"][test["needs"]]
                self.assertTrue(build["with"]["upload_build_output"])
                self.assertTrue(build["with"]["share_docker_image"])
                steps = test["steps"]
                download = next(step for step in steps if "download-artifact@" in step.get("uses", ""))
                restore = next(
                    step for step in steps if step.get("uses") == "./.github/actions/restore-ci-docker-image"
                )
                self.assertLess(steps.index(download), steps.index(restore))
                self.assertEqual(download["with"]["path"], restore["with"]["artifact-dir"])


@unittest.skipUnless(BASH, "Bash is required to exercise the composite action")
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
            "GH_LOG": (root / "gh.log").as_posix(),
            "DOCKERFILE": (root / "Dockerfile").as_posix(),
            "IMAGE_NAME": IMAGE,
            "BUILD_ARGS": "",
            "GITHUB_TOKEN": "",
            "GITHUB_ACTOR": "example",
            "GITHUB_REPOSITORY": "microsoft/onnxruntime",
            "PUBLISHED_DIGEST": DIGEST,
            "FIXTURE_DIGEST": DIGEST,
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

    def test_build_action_never_pushes_on_pr_or_main(self):
        for ref, event, pull_status in (
            ("refs/pull/42/merge", "pull_request", "1"),
            ("refs/heads/main", "push", "1"),
            ("refs/heads/main", "push", "0"),
        ):
            with self.subTest(ref=ref, pull_status=pull_status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result = self.run_script(
                    ACTION["runs"]["steps"][-1]["run"],
                    directory,
                    GITHUB_REF=ref,
                    GITHUB_EVENT_NAME=event,
                    PULL_STATUS=pull_status,
                    GITHUB_TOKEN="test-only-placeholder",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = (root / "docker.log").read_text(encoding="utf-8").splitlines()
                self.assertFalse(any(command.startswith("push ") for command in commands))
                self.assertEqual(any(command.startswith("build ") for command in commands), pull_status == "1")
                outputs = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                self.assertEqual(outputs["cache-hit"], "true" if pull_status == "0" else "false")
                self.assertIn(f"pull {IMAGE}@{DIGEST}", commands)
                self.assertIn("workflows/publish_ci_docker_images.yml/runs", (root / "gh.log").read_text())
                if pull_status == "1":
                    self.assertTrue(any("BUILD_UID=1001" in command for command in commands))
                else:
                    self.assertEqual(outputs["full-image-name"], f"{IMAGE}@{DIGEST}")

    def test_missing_or_invalid_publisher_metadata_does_not_pull_a_tag(self):
        for digest in ("", "sha256:invalid", "latest"):
            with self.subTest(digest=digest), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result = self.run_script(
                    ACTION["runs"]["steps"][-1]["run"],
                    directory,
                    PULL_STATUS="0",
                    PUBLISHED_DIGEST=digest,
                    GITHUB_TOKEN="test-only-placeholder",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = (root / "docker.log").read_text().splitlines()
                self.assertNotIn("pull", [command.split()[0] for command in commands])
                self.assertIn("build", [command.split()[0] for command in commands])

    def test_build_action_rejects_image_uid_mismatch(self):
        for pull_status in ("0", "1"):
            with self.subTest(pull_status=pull_status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result = self.run_script(
                    ACTION["runs"]["steps"][-1]["run"],
                    directory,
                    PULL_STATUS=pull_status,
                    IMAGE_UID="1000",
                    GITHUB_TOKEN="test-only-placeholder",
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("::error::Image UID 1000 does not match runner UID 1001", result.stdout)

    def test_uid_changes_cache_tag_and_build_user(self):
        image_refs = []
        for uid in ("1000", "1001"):
            with self.subTest(uid=uid), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result = self.run_script(
                    ACTION["runs"]["steps"][-1]["run"],
                    directory,
                    PULL_STATUS="0",
                    RUNNER_UID=uid,
                    IMAGE_UID=uid,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                outputs = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                image_refs.append(outputs["cache-tag"])
        self.assertNotEqual(*image_refs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result = self.run_script(ACTION["runs"]["steps"][-1]["run"], directory, RUNNER_UID="1000", IMAGE_UID="1000")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = (root / "docker.log").read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("BUILD_UID=1000" in command for command in commands))

    def test_dependency_manifest_changes_cache_tag(self):
        image_refs = []
        for dependency_pin in ("protobuf;v1", "protobuf;v2"):
            with self.subTest(dependency_pin=dependency_pin), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                (root / "cmake").mkdir()
                (root / "cmake/deps.txt").write_text(dependency_pin + "\n", encoding="utf-8")
                result = self.run_script(ACTION["runs"]["steps"][-1]["run"], directory, PULL_STATUS="0")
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
                result = self.run_script(ACTION["runs"]["steps"][-1]["run"], directory, BUILD_ARGS=build_args)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                output = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                image_refs.append(output["full-image-name"])
                commands = (root / "docker.log").read_text(encoding="utf-8")
                value = "two words" if '"two words"' in build_args else "two"
                self.assertIn(f"--build-arg LABEL={value} --build-arg EMPTY= --build-arg BUILD_UID=1001", commands)
        self.assertNotEqual(*image_refs)

    def test_rejects_build_args_with_ambiguous_values(self):
        for build_args in ("--build-arg NAME", "--build-arg NAME=1 --build-arg=NAME=2", "--build-arg BUILD_UID=55"):
            with self.subTest(build_args=build_args), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result = self.run_script(ACTION["runs"]["steps"][-1]["run"], directory, BUILD_ARGS=build_args)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse((root / "docker.log").exists())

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
            result = self.run_script(
                ACTION["runs"]["steps"][-1]["run"], directory, FORCE_REBUILD="true", PULL_STATUS="0"
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = (root / "docker.log").read_text(encoding="utf-8").splitlines()
            self.assertFalse(any(command.startswith("pull ") for command in commands))
            self.assertTrue(any(command.startswith("build --no-cache ") for command in commands))

    def test_publisher_pushes_and_logs_out(self):
        script = next(step["run"] for step in WORKFLOW["jobs"]["publish"]["steps"] if step["name"] == "Publish image")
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
            self.assertEqual((root / "ci-image-digest.txt").read_text().strip(), DIGEST)

    def test_stage_and_restore_use_the_same_image_reference(self):
        stage = next(
            step["run"]
            for step in REUSABLE["jobs"]["build_test_pipeline"]["steps"]
            if step["name"] == "Stage Docker image for downstream tests"
        )
        for cache_hit in ("true", "false"):
            with self.subTest(cache_hit=cache_hit), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ref = f"{IMAGE}@{DIGEST}" if cache_hit == "true" else DIGEST
                image = ref if cache_hit == "true" else f"{IMAGE}:sha256-test"
                result = self.run_script(stage, directory, IMAGE=image, CACHE_HIT=cache_hit, BUILD_DIR=root.as_posix())
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                result = self.run_script(
                    RESTORE["runs"]["steps"][0]["run"], directory, ARTIFACT_DIR=root.as_posix(), PULL_STATUS="0"
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual((root / "output").read_text().strip(), f"full-image-name={ref}")
                commands = (root / "docker.log").read_text().splitlines()
                self.assertIn(f"run --rm --entrypoint id {ref} -u", commands)
                self.assertEqual(f"pull {ref}" in commands, cache_hit == "true")
                self.assertEqual(any(command.startswith("image load ") for command in commands), cache_hit == "false")


if __name__ == "__main__":
    unittest.main()
