# ONNX Runtime Node.js Binding

ONNX Runtime Node.js binding enables Node.js applications to run ONNX model inference.

## Usage

Install the latest stable version:

```
npm install onnxruntime-node
```

Install the nightly version:

```
npm install onnxruntime-node@dev
```

Refer to [ONNX Runtime JavaScript examples](https://github.com/microsoft/onnxruntime-inference-examples/tree/main/js) for samples and tutorials.

## Requirements

ONNXRuntime works on Node.js v16.x+ (recommend v20.x+) or Electron v15.x+ (recommend v28.x+).

The following table lists the supported versions of ONNX Runtime Node.js binding provided with pre-built binaries.

| EPs/Platforms | Windows x64        | Windows arm64      | Linux x64          | Linux arm64        | MacOS x64          | MacOS arm64        |
| ------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| CPU           | ✔️                 | ✔️                 | ✔️                 | ✔️                 | ✔️                 | ✔️                 |
| WebGPU        | ✔️ <sup>\[1]</sup> | ✔️ <sup>\[1]</sup> | ✔️ <sup>\[1]</sup> | ❌ <sup>\[2]</sup> | ✔️ <sup>\[1]</sup> | ✔️ <sup>\[1]</sup> |
| DirectML      | ✔️                 | ✔️                 | ❌                 | ❌                 | ❌                 | ❌                 |
| CUDA          | ❌                 | ❌                 | ✔️<sup>\[3]</sup>  | ❌                 | ❌                 | ❌                 |
| CoreML        | ❌                 | ❌                 | ❌                 | ❌                 | ✔️                 | ✔️                 |

- \[1]: WebGPU support is currently experimental.
- \[2]: WebGPU support is not available on Linux arm64 yet in the pre-built binaries.
- \[3]: CUDA 13 (default) or CUDA 12. See [CUDA EP Installation](#cuda-ep-installation) for details.

To use on platforms without pre-built binaries, you can build Node.js binding from source and consume it by `npm install <onnxruntime_repo_root>/js/node/`. See also [instructions](https://onnxruntime.ai/docs/build/inferencing.html#apis-and-language-bindings) for building ONNX Runtime Node.js binding locally.

## Session creation

`InferenceSession.create()` defers native initialization and model loading to the next event-loop turn.
Sessions with `epContextDataRead` load on a native worker thread so JavaScript can service read callbacks.
Other sessions retain the synchronous native fast path after that initial deferral.

# GPU Support

Right now, the Windows version supports WebGPU execution provider and DML execution provider. Linux x64 can use CUDA and TensorRT.

## CUDA EP Installation

On Linux x64, the installer downloads the CUDA 13 and TensorRT execution provider binaries by default. To select CUDA 12, set `ONNXRUNTIME_NODE_INSTALL` during installation.

```sh
ONNXRUNTIME_NODE_INSTALL=cuda12 npm install onnxruntime-node
```

The CUDA 12 build requires CUDA 12.8 or later in the 12.x series and cuDNN 9. See the [CUDA EP requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements). Installation fails if the [CUDA 12 NuGet feed](https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/nuget/v3/index.json) lacks the matching package version.

Use `ONNXRUNTIME_NODE_INSTALL=cuda13` to request CUDA 13 explicitly. To skip the download, set `ONNXRUNTIME_NODE_INSTALL=skip` or pass `--onnxruntime-node-install=skip`. The deprecated `ONNXRUNTIME_NODE_INSTALL_CUDA=v12` setting also selects CUDA 12. CUDA 11 support ended in v1.22.

## License

License information can be found [here](https://github.com/microsoft/onnxruntime/blob/main/README.md#license).
