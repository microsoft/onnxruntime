# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ACTION = yaml.safe_load((ROOT / ".github/actions/build-docker-image/action.yml").read_text(encoding="utf-8"))
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/publish_ci_docker_images.yml").read_text(encoding="utf-8"))
BASH = shutil.which("bash")
DOCKER_STUB = """
id() { echo "$RUNNER_UID"; }
docker() {
  printf '%s\\n' "$*" >> "$DOCKER_LOG"
  case "$1" in
    pull) return "$PULL_STATUS" ;;
    login) cat > /dev/null ;;
  esac
}
"""


def runner_arch(runs_on):
    labels = [runs_on] if isinstance(runs_on, str) else runs_on
    return "arm64" if any("arm64" in label for label in labels) else "x64"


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
            )
            for row in publish["strategy"]["matrix"]["include"]
        }
        consumed = set()
        for path in (ROOT / ".github/workflows").glob("*.yml"):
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
                        )
                    )
        self.assertEqual(variants, consumed)
        self.assertEqual(set(WORKFLOW.get("on", WORKFLOW.get(True))), {"push", "workflow_dispatch"})
        self.assertEqual(publish["environment"], "ghcr-publish")
        self.assertIn("github.ref_protected", publish["if"])
        self.assertEqual(publish["steps"][-1]["if"], "steps.image.outputs.cache-hit == 'false'")


@unittest.skipUnless(BASH, "Bash is required to exercise the composite action")
class TestBuildDockerImage(unittest.TestCase):
    def run_script(self, script, directory, **overrides):
        root = Path(directory)
        env = {
            **os.environ,
            "GITHUB_WORKSPACE": root.as_posix(),
            "GITHUB_OUTPUT": (root / "output").as_posix(),
            "RUNNER_TEMP": root.as_posix(),
            "DOCKER_LOG": (root / "docker.log").as_posix(),
            "DOCKERFILE": (root / "Dockerfile").as_posix(),
            "IMAGE_NAME": "ghcr.io/example/ci-image",
            "BUILD_ARGS": "",
            "GITHUB_TOKEN": "",
            "PULL_STATUS": "1",
            "RUNNER_UID": "1001",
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
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                commands = (root / "docker.log").read_text(encoding="utf-8").splitlines()
                self.assertFalse(any(command.startswith("push ") for command in commands))
                self.assertEqual(any(command.startswith("build ") for command in commands), pull_status == "1")
                outputs = dict(line.split("=", 1) for line in (root / "output").read_text().splitlines())
                self.assertEqual(outputs["cache-hit"], "true" if pull_status == "0" else "false")
                if pull_status == "1":
                    self.assertTrue(any("BUILD_UID=1001" in command for command in commands))

    def test_build_action_rejects_runner_uid_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result = self.run_script(ACTION["runs"]["steps"][-1]["run"], directory, RUNNER_UID="1000")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("::error::Runner UID 1000", result.stdout)
            self.assertFalse((root / "docker.log").exists())

    def test_publisher_requires_credentials_and_cleans_up_login(self):
        script = WORKFLOW["jobs"]["publish"]["steps"][-1]["run"]
        for token in ("", "test-only-placeholder"):
            with self.subTest(has_token=bool(token)), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result = self.run_script(
                    script,
                    directory,
                    IMAGE="ghcr.io/example/ci-image:sha256-test",
                    PUBLISH_USER="example",
                    PUBLISH_TOKEN=token,
                )
                if token:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    commands = (root / "docker.log").read_text(encoding="utf-8")
                    self.assertIn("push ghcr.io/example/ci-image:sha256-test", commands)
                    self.assertIn("logout ghcr.io", commands)
                    self.assertFalse(list(root.glob("ghcr-publish.*")))
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("::error::Configure", result.stdout)
                    self.assertFalse((root / "docker.log").exists())


if __name__ == "__main__":
    unittest.main()
