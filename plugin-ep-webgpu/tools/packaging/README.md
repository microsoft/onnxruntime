# WebGPU Plugin EP Packaging Tasks

[`run_task.py`](run_task.py) runs the tasks that build, package and test the WebGPU plugin EP packages.

A packaging pipeline runs one task per step and provides the machines, containers and artifact transfer between them.
The tasks contain the build options, file layouts, versioning and test procedures, so the pipeline definitions can live
elsewhere and rarely need to change.

## Tasks

Run `python run_task.py --help` for the list of tasks and `python run_task.py <task> --help` for a description of a
task and its arguments.

The task names and arguments, and the layout of their inputs and outputs, are the interface between packaging
pipelines and this directory. A pipeline may build a different commit than the one its definition was written for, so
prefer backward compatible changes to avoid needing to coordinate pipeline updates. If pipelines need to detect newer
features, an interface version query could be added to `run_task.py`.

## Local use

For example, on Windows x64 from the repository root, with the [build prerequisites](https://onnxruntime.ai/docs/build/)
installed and `nuget.exe` on `PATH`:

```powershell
$tasks = "plugin-ep-webgpu\tools\packaging\run_task.py"
$out = "build\webgpu_plugin_packaging"

# Compute the package versions for this packaging run.
python $tasks create-build-info --version-type dev --output-build-info-dir $out\build_info

# Build the plugin EP for this platform and collect the binaries that ship in $out\binaries\win-x64.
python $tasks build-binaries --input-build-info-dir $out\build_info --build-dir $out\build --output-binaries-dir $out\binaries

# Package the binaries into a Python wheel, then install and test it.
python $tasks package-wheel --input-binaries-dir $out\binaries --output-wheel-dir $out\wheel
python $tasks test-wheel --input-wheel-dir $out\wheel

# Build the NuGet package's managed assembly with the binaries of the given platforms, pack it, then test it.
python $tasks build-nuget-assembly --input-binaries-dir $out\binaries --output-nuget-staging-dir $out\nuget_staging --platforms win-x64
python $tasks package-nuget --input-nuget-staging-dir $out\nuget_staging --output-nuget-dir $out\nuget
python $tasks test-nuget --input-nuget-dir $out\nuget

# Create the Foundry Local zips for the given platforms.
python $tasks package-foundry-local-zips --input-binaries-dir $out\binaries --output-foundry-local-zips-dir $out\zips --platforms win-x64
```

## Unit tests

```
python -m pytest plugin-ep-webgpu/tools/packaging
```

## Reference packaging pipelines

Two GitHub Actions workflows show how to construct a packaging pipeline from the tasks. They are examples, not the
pipelines that produce released packages, and they don't sign the packages.

[`webgpu_plugin_packaging_reference.yml`](../../../.github/workflows/webgpu_plugin_packaging_reference.yml) runs the
build and package tasks.

[`webgpu_plugin_packaging_test_reference.yml`](../../../.github/workflows/webgpu_plugin_packaging_test_reference.yml)
runs the test tasks on its packages. Keeping the tests in a separate workflow lets them be rerun without rebuilding.
