# Build WebGPU with the D3D12 Agility SDK

Use `--use_dawn_agility_sdk` to build Dawn's D3D12 backend with ONNX Runtime's pinned retail D3D12 Agility SDK.

For the WebGPU Plugin EP wheel (`onnxruntime-ep-webgpu`), first build the shared plugin library and then package it:

```powershell
python tools\ci_build\build.py `
  --build_dir build\WebGpuPlugin `
  --no_telemetry `
  --config Release `
  --update --build `
  --use_webgpu shared_lib `
  --use_dawn_agility_sdk `
  --skip_tests `
  --parallel

python plugin-ep-webgpu\python\build_wheel.py `
  --binary_dir build\WebGpuPlugin\Release\Release `
  --version 0.1.0.devYYYYMMDD `
  --use-dawn-agility-sdk `
  --output_dir dist
```

For a local ONNX Runtime Python wheel with the built-in WebGPU EP:

```powershell
python tools\ci_build\build.py `
  --build_dir build\Windows `
  --no_telemetry `
  --config Release `
  --update --build `
  --use_webgpu `
  --use_dawn_agility_sdk `
  --build_wheel `
  --skip_tests `
  --parallel
```

Wheels with the built-in WebGPU EP are no longer officially published. Local builds retain Agility SDK support
for now; the built-in WebGPU EP is planned for removal. Use the plugin EP for the published package workflow.

This option supports Windows desktop x86, x64, and ARM64 targets. Windows ARM32, ARM64EC, and WindowsStore/UWP targets
are not supported. Both local built-in WebGPU EP Python wheels and WebGPU Plugin EP Python wheels are supported.
C#, NuGet, Java, and Node.js packaging through `build.py` is not supported because those paths do not deploy the
required DLLs; plugin NuGet packaging uses the separate `plugin-ep-webgpu/csharp/pack_nuget.py` script.
Custom Dawn checkouts selected with `onnxruntime_CUSTOM_DAWN_SRC_PATH` are not supported.

The pinned SDK requires Windows 10 version 1909 or newer. For versions 1909, 2004, and 20H2, the minimum OS build
revisions are:

- Version 1909: revision 1350 or newer (build 18363.1350).
- Versions 2004 and 20H2: revision 789 or newer.

Later Windows versions do not require a separate revision check. The presence of `%SystemRoot%\System32\D3D12Core.dll`
also confirms that the system has the Agility SDK loader update. See Microsoft's
[Agility SDK setup guide](https://devblogs.microsoft.com/directx/gettingstarted-dx12agility/#setup) for details.

Shader Model 6.10 and LinAlg availability depend on the GPU and driver.
At runtime, Dawn loads the SDK DLLs from the `D3D12` directory next to the Dawn module. In a local wheel with the
built-in WebGPU EP this is `onnxruntime/capi/D3D12`; in the WebGPU plugin wheel it is `onnxruntime_ep_webgpu/D3D12`.
Keep the `D3D12` directory with the module when copying binaries. If the Windows Agility SDK loader or
`D3D12/D3D12Core.dll` is missing, Dawn can abort during D3D12 initialization.
Look for `[AgilitySDK] active` in the Dawn log to confirm successful activation.

For direct CMake configuration, enable `onnxruntime_USE_WEBGPU`, `onnxruntime_ENABLE_DAWN_BACKEND_D3D12`, and
`DAWN_USE_AGILITY_SDK`. The SDK is downloaded to `third_party/agility-sdk` in the Dawn source tree managed by ONNX
Runtime.
