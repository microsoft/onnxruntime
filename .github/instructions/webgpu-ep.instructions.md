---
description: "Route native WebGPU EP implementation and review to its scoped correctness, portability, registration, and validation checks."
applyTo: "onnxruntime/core/providers/webgpu/**,onnxruntime/contrib_ops/webgpu/**,onnxruntime/test/providers/webgpu/**,onnxruntime/test/webgpu/**,include/onnxruntime/core/providers/webgpu/**,onnxruntime/core/session/plugin_ep/ep_factory_webgpu.*,plugin-ep-webgpu/**,cmake/onnxruntime_providers_webgpu.cmake,cmake/patches/dawn/**,cgmanifests/webgpu/**,tools/python/wgsl_gen.py,tools/python/wgsl_template/**,onnxruntime/wasm/post-webgpu.js,js/web/lib/wasm/webgpu-ep-options.ts,.github/actions/webgpu-validate-shader-key/**,.github/workflows/*webgpu*.yml,.github/workflows/wgsl_template_tests.yml"
---

# Native WebGPU Execution Provider

For implementation and review, follow the scope gate in
[`code-review-webgpu`](../skills/code-review-webgpu/SKILL.md).
Trace effects through callers, including shared helpers outside these paths,
and select all applicable references. For reviews also follow
[`code-review`](../skills/code-review/SKILL.md).

The same EP serves native Dawn, browser WebAssembly and the WebGPU plugin.
For deprecated JSEP, follow [its policy](jsep-deprecated.instructions.md)
and check the native counterpart of a kernel fix before deciding applicability.
