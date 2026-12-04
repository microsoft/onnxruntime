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
BASH = shutil.which("bash")
DOCKER_STUB = """
python3() { "$TEST_PYTHON" "$@"; }
id() { echo "$RUNNER_UID"; }
docker() {
  printf '%s\\n' "$*" >> "$DOCKER_LOG"
  case "$1" in
    pull) return "$PULL_STATUS" ;;
    build) printf '%s\\n' "$@" > "$DOCKER_LOG.build" ;;
    login) cat > /dev/null ;;
    run) echo "$IMAGE_UID" ;;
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
        self.assertEqual(set(WORKFLOW.get("on", WORKFLOW.get(True))), {"push", "schedule", "workflow_dispatch"})
        self.assertIn("github.repository == 'microsoft/onnxruntime'", publish["if"])
        self.assertIn("github.ref_protected", publish["if"])
        self.assertEqual(publish["steps"][1]["with"]["force-rebuild"], "true")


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
            "DOCKERFILE": (root / "Dockerfile").as_posix(),
            "IMAGE_NAME": "ghcr.io/example/ci-image",
            "BASE_IMAGE_FAMILY": "",
            "BUILD_ARGS": "",
            "TEST_PYTHON": Path(sys.executable).as_posix(),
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
                self.assertFalse(any("BUILD_UID" in command for command in commands))

    def test_build_action_rejects_image_uid_mismatch(self):
        for pull_status in ("0", "1"):
            with self.subTest(pull_status=pull_status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
                result = self.run_script(
                    ACTION["runs"]["steps"][-1]["run"], directory, PULL_STATUS=pull_status, IMAGE_UID="1000"
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("::error::Image UID 1000 does not match runner UID 1001", result.stdout)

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

    def test_dependency_pin_changes_cache_tag(self):
        image_tags = []
        for pin in ("one", "two"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                context = root / "context"
                context.mkdir()
                dockerfile = context / "Dockerfile"
                dockerfile.write_text("FROM scratch\nCOPY scripts/deps.txt /deps.txt\n", encoding="utf-8")
                (root / "cmake").mkdir()
                (root / "cmake/deps.txt").write_text(f"dep;{pin}\n", encoding="utf-8")
                result = self.run_script(
                    ACTION["runs"]["steps"][-1]["run"], directory, DOCKERFILE=dockerfile.as_posix(), PULL_STATUS="0"
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("cache-hit=true", (root / "output").read_text(encoding="utf-8"))
                image_tags.append((root / "docker.log").read_text(encoding="utf-8").splitlines()[0])
        self.assertNotEqual(*image_tags)

    def test_quoted_build_args_are_passed_verbatim_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result = self.run_script(
                ACTION["runs"]["steps"][-1]["run"],
                directory,
                BUILD_ARGS="""--build-arg='LABEL=two words' --build-arg EMPTY= --build-arg LABEL=override""",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = (root / "docker.log.build").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                args[: args.index("-t")],
                ["build", "--build-arg", "LABEL=two words", "--build-arg", "EMPTY=", "--build-arg", "LABEL=override"],
            )

    def test_unsupported_build_option_fails_before_pull(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
            result = self.run_script(ACTION["runs"]["steps"][-1]["run"], directory, BUILD_ARGS="--network=host")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unsupported Docker build option", result.stderr)
            self.assertFalse((root / "docker.log").exists())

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
