# WebGPU Plugin EP Packaging Tasks

[`run_task.py`](run_task.py) runs the steps that produce and test the WebGPU plugin EP packages:
per-platform Python wheels, a multi-platform NuGet package and per-platform zips for Foundry Local.

Packaging pipelines call one task per step. Pipelines provide the machines, containers, signing and artifact transfer;
the tasks contain the build options, file layouts, versioning and test procedures. Keeping the logic here lets the
pipeline definitions live elsewhere and change rarely.

[`webgpu_plugin_packaging_reference.yml`](../../../.github/workflows/webgpu_plugin_packaging_reference.yml) is a
reference packaging pipeline that runs the build and package tasks without signing, and
[`webgpu_plugin_packaging_test_reference.yml`](../../../.github/workflows/webgpu_plugin_packaging_test_reference.yml)
runs the test tasks on its packages. Keeping the tests in a separate pipeline lets them be rerun without rebuilding.

## Interface

The task names, arguments, input and output layouts below are the interface between pipelines and this directory.
Pipelines may build a different commit than the one their definition was written for, so keep changes backward
compatible: add tasks or optional arguments instead of changing existing ones.

Run `python run_task.py <task> --help` for the full argument descriptions.

### Platforms

Platform IDs are `win-x64`, `win-arm64`, `linux-x64`, `linux-arm64` and `macos-arm64`. Tasks that build or package
for a single platform use the host platform, so run them on a native host (or, for Linux, in the build container) with
a native Python.

### Tasks

| Task | Runs | Arguments | Output |
| --- | --- | --- | --- |
| `create-build-info` | Once per run | `--version-type {dev,release}`, `--config` (default `Release`), `--output-dir` | `build_info.json` |
| `build-binaries` | Per platform | `--build-info`, `--build-dir`, `--output-dir`, `-- <extra build.py args>` | Platform binaries directory (see below) |
| `package-wheel` | Per platform | `--input-dir` (platform binaries), `--output-dir` | `onnxruntime_ep_webgpu-*.whl` |
| `test-wheel` | Per platform | `--input-dir` (wheel directory) | |
| `build-nuget-assembly` | Once | `--input-dir` (directory of platform binaries directories), `--output-dir`, `--platforms` | NuGet staging directory |
| `package-nuget` | Once | `--input-dir` (NuGet staging directory), `--output-dir` | `Microsoft.ML.OnnxRuntime.EP.WebGpu.*.nupkg` and `.snupkg` |
| `test-nuget` | Per platform | `--input-dir` (`.nupkg` directory) | |
| `package-foundry-local-zips` | Once | `--input-dir` (directory of platform binaries directories), `--output-dir`, `--platforms` | `webgpu_ep_<version>_<platform>.zip`, `version/<version>` |

- `create-build-info` computes the package version once, so all packages from a run share it. A `dev` version is
  `<VERSION_NUMBER>-dev.<UTC commit timestamp>+<commit SHA>`; a `release` version is `VERSION_NUMBER` and requires the
  `Release` config. It also records the source commit and a unique build ID. Run it in a git checkout.
- `build-binaries` builds with `tools/ci_build/build.py` and adds the options that define the package. Pass options
  that depend on the CI environment after `--`, e.g. `--use_vcpkg_ms_internal_asset_cache` or telemetry options. The
  task's own options, such as the config and the plugin EP version, take precedence over forwarded ones. On
  Windows it first stages the pinned Dawn Agility SDK through the feeds in `NuGet.config`, so `nuget.exe` must be on
  `PATH`. It checks that each staged binary matches the platform architecture.
- `--platforms` takes the comma-separated IDs of the platforms to include. Multi-platform tasks check that all
  platform binaries come from the same `create-build-info` output, i.e. have the same version, config, source commit
  and build ID.
- The test tasks install the package in a new environment with the minimum supported ONNX Runtime version from
  [`MIN_ONNXRUNTIME_VERSION`](../../MIN_ONNXRUNTIME_VERSION). Variables such as `ORT_WEBGPU_TEST_REQUIRE_EP_DEVICE`,
  `ORT_WEBGPU_TEST_REQUIRE_AGILITY_SDK` and `ORT_WEBGPU_EP_ALLOW_SOFTWARE_ADAPTER` describe the test machine and are
  set by the pipeline. The NuGet package contains every platform's binaries; `test-nuget` tests those of the host
  platform and needs the .NET 8 SDK. It restores the plugin EP package only from the tested `.nupkg`, using the other
  settings of the NuGet configuration.
- `--ort-source-dir` (default: the parent of `plugin-ep-webgpu`) locates `build.py`, `cmake/deps.txt` and
  `NuGet.config` for the tasks that need them.
- `--nuget-config` (default: `<ort-source-dir>/NuGet.config`) selects the NuGet package sources for `build-binaries`,
  `build-nuget-assembly`, `package-nuget` and `test-nuget`. Use it where nuget.org is only available through another
  feed.
- Output directories must be empty or not exist.

### Platform binaries directory

`build-binaries` writes:

```
build_info.json        # build_info.json from create-build-info, plus the platform
bin/                   # files that ship; sign these before packaging
version/<version>      # empty file named after the package version
```

`bin/` contains `onnxruntime_providers_webgpu.dll` and `.pdb`, `dxcompiler.dll` and `D3D12/` (the Agility SDK
runtime) on Windows, `libonnxruntime_providers_webgpu.so` on Linux and `libonnxruntime_providers_webgpu.dylib` on
macOS.

### Signing

Signing happens in the pipeline between tasks:

1. After `build-binaries`, sign the native binaries in `bin/`.
2. After `build-nuget-assembly`, sign `Microsoft.ML.OnnxRuntime.EP.WebGpu.dll` in the staging directory.
3. After `package-nuget`, sign the `.nupkg`.

## Local use

For example, on Windows x64 from the repository root, with the [build prerequisites](https://onnxruntime.ai/docs/build/)
installed and `nuget.exe` on `PATH`:

```powershell
$tasks = "plugin-ep-webgpu\tools\packaging\run_task.py"
$out = "build\webgpu_plugin_packaging"
python $tasks create-build-info --version-type dev --output-dir $out\build_info
python $tasks build-binaries --build-info $out\build_info\build_info.json --build-dir $out\build --output-dir $out\binaries\win-x64
python $tasks package-wheel --input-dir $out\binaries\win-x64 --output-dir $out\wheel
python $tasks test-wheel --input-dir $out\wheel
python $tasks build-nuget-assembly --input-dir $out\binaries --output-dir $out\nuget_staging --platforms win-x64
python $tasks package-nuget --input-dir $out\nuget_staging --output-dir $out\nuget
python $tasks test-nuget --input-dir $out\nuget
python $tasks package-foundry-local-zips --input-dir $out\binaries --output-dir $out\zips --platforms win-x64
```

## Tests

```
python -m pytest plugin-ep-webgpu/tools/packaging
```
