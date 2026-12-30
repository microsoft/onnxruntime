# Workstream `plugin-boundary`: Plugin Boundary and Web/Wasm Integration

Status: In progress. Generic static plugin EP registration is implemented in PR #32395, and the WebGPU EP can be built
through it with `--use_webgpu static_plugin`. ORT Web migration and the remaining lifetime work are outstanding.

[WebGPU EP extraction overview](../webgpu_ep_extraction.md)

## Objective

Make the public plugin EP interface the only runtime boundary between ONNX Runtime (ORT) and the WebGPU EP.

The same WebGPU EP implementation must work in two linkage modes:

| Host | Linkage | Factory discovery |
| --- | --- | --- |
| Native ORT | Shared plugin library | Runtime symbol lookup |
| `onnxruntime-web` | Static library | Direct factory registration |

Static linking is used only for `onnxruntime-web`, which cannot load a dynamic library. Other hosts load the shared
plugin library.

This workstream owns the generic ORT infrastructure and host integration needed to make those modes equivalent. It
does not own WebGPU EP kernels, Dawn, shader tooling, or the provider's standalone build and release system.

## Desired end state

- The WebGPU EP implements `OrtEpFactory` and `OrtEp` once.
- Dynamic and static linkage differ only in factory discovery, symbol visibility, and lifetime wiring.
- No WebGPU EP code path reaches into `IExecutionProvider`, `OpKernel`, `Tensor`, `KernelRegistry`, or other private ORT
  interfaces.
- `onnxruntime-web` registers the statically linked factory through a generic ORT facility.
- Browser objects cross a narrow, documented boundary with explicit ownership and lifetime rules.
- Native hosts can load the WebGPU EP as an optional plugin without core ORT packages depending on it.
- The built-in WebGPU EP is removed after parity is demonstrated.

## Static plugin registration

ORT core can register a statically linked plugin EP through the same factory lifecycle as a shared plugin library,
skipping only library loading and symbol lookup. This is implemented in PR #32395: ORT core keeps a build-time list of
linked factory entry points and registers them during `OrtEnv` creation. The WebGPU EP is built this way with
`--use_webgpu static_plugin`.

Static registration exists only because `onnxruntime-web` cannot load EP libraries dynamically. If it gains that
ability, it would load the WebGPU plugin EP like other hosts do, and static registration would no longer be needed.
Scenarios that `onnxruntime-web` cannot reach are therefore unsupported, even where native static-plugin builds, which
are used for testing, can reach them:

- **Environment recreation:** `onnxruntime-web` creates its environment once and never releases it.
- **Unregistration:** `onnxruntime-web` does not expose the API to register or unregister EP libraries.
- **Multiple static plugin EPs in one binary:** `onnxruntime-web` links only the WebGPU EP. Plugins built on the EP
  API adapter would also share header-defined globals, such as the adapter's default logger.

Minimal builds are rejected at configure time, since they exclude the plugin EP infrastructure. The design decisions,
limitations, and validation results are in [Static Plugin EP Registration](static_plugin_ep_registration_design.md).

## Process-global ownership and teardown

Static linking removes the dynamic-library unload boundary. In the shared plugin, `ReleaseEpFactory` cleans up
process-global state: it clears the WebGPU EP's global contexts and kernel-registry caches, destroys the global logger
wrapper, and shuts down protobuf. In a statically linked process, state the host owns must survive that call, so
`ReleaseEpFactory` must release only state the factory owns. A prototype that executes correctly but retains unsafe
dynamic cleanup behavior does not satisfy static parity.

There is one WebGPU EP factory per environment. Because `onnxruntime-web` never releases its environment, its factory is
never released or replaced.

Current state of each subsystem:

- **Protobuf** is host-owned. Its shutdown is compiled out of static builds.
- **The logger** is host-owned. The provider keeps only a non-owning wrapper around the `OrtLogger` that ORT passes to
  `CreateEpFactories`, and destroys the wrapper in `ReleaseEpFactory` without affecting the host logger.
- **The kernel-registry caches** are factory-owned. The built-in EP is compiled out of the static build, so only the
  plugin uses them.
- **The WebGPU EP's contexts** are not yet settled. `ReleaseEpFactory` releases them, but `onnxruntime-web` also reads
  them through a private call, `OrtGetWebGpuDevice`. That is safe today only because the factory is never released.
  Their ownership depends on the [browser bridge](#browserwasm-bridge) replacing that call.

Partial initialization failure must also be handled: state the provider creates before a failure must be released
without affecting a later attempt. On the ORT side, failed static registration already rolls back and unpublishes the
environment.

## WebGPU EP plugin-path parity

The shared-library plugin form already builds and ships. The deliverable here is the static form for `onnxruntime-web`,
plus lifetime correctness in both. Exercise the same factory, device discovery, provider options,
allocator, data transfer, graph assignment, and execution code in each.

Parity work includes:

- Native shared-plugin execution.
- Native static registration as a focused test host where useful.
- Emscripten static registration.
- Provider option behavior.
- GPU tensor and buffer interoperability.
- Error and diagnostic behavior.
- Process, environment, factory, and session lifetime behavior.

The built-in WebGPU EP remains only as a temporary comparison baseline.

## Plugin API gap closure

The shared plugin already ships and uses only the public API at runtime: the EP API adapter converts public handles to
the ORT types the kernels are written against, inside the plugin. The provider's remaining private dependencies are
mostly code it compiles in, which `provider-isolation` copies or replaces. Runtime gaps are expected mainly where
`onnxruntime-web` uses the provider in ways native hosts do not.

Each gap should be resolved by:

1. An existing public `OrtApi` or `OrtEpApi` operation.
2. A public plugin EP API addition when a confirmed gap represents a stable runtime boundary useful beyond the WebGPU
   EP.
3. A provider-owned helper or replacement in the `provider-isolation` workstream.

Stable API additions have a high compatibility cost. Convenience helpers and provider implementation details should
not be moved into ORT's public API merely to simplify extraction.

Known gaps:

- **External-data loading in WebAssembly:** the static plugin cannot expose the built-in EP's direct
  external-initializer loading through the current EP ABI, so GPU-targeted external weights are staged through the
  WebAssembly heap. #33937 proposed an optional `OrtEp::CreateExternalDataLoader` callback for this and was closed
  without merging.
- **Host access to WebGPU devices:** `onnxruntime-web` obtains device handles through a private call into the provider;
  see [Browser/Wasm bridge](#browserwasm-bridge).
- **EP default configuration:** the adapter's `Missing parts` section in
  `onnxruntime/core/providers/webgpu/ep/README.md` records the lack of a way to set EP defaults before a session
  exists, equivalent to the existing `SetCurrentGpuDeviceId`. The factory reads environment configuration entries, so
  this matters only for hosts that do not expose environment configuration.

The Windows native static plugin runs the full test suite in CI, but `onnxruntime-web` has run on the static plugin
only in a local prototype. Moving its shipping builds onto the static plugin, and the provider-isolation dependency
inventory, may find further gaps.

## Browser/Wasm bridge

Define the smallest stable interface needed to pass JavaScript-owned WebGPU objects between ORT Web and the provider.

The ORT repository should retain generic Wasm module assembly, JavaScript package behavior, and ORT lifecycle wiring.
The WebGPU EP repository should own behavior specific to the EP. The boundary must define:

- `GPUDevice` and `GPUBuffer` representation.
- Ownership, reference, and destruction rules.
- Threading and async behavior.
- Device-loss propagation.
- Validation and error reporting.
- Compatibility with JavaScript and Emscripten changes.

The bridge should not expose unrelated ORT private implementation details.

Today `onnxruntime-web` crosses this boundary through a private interface: `OrtGetWebGpuDevice` in
`onnxruntime/wasm/api.cc` calls the provider-internal `onnxruntime::webgpu::GetDevice()`, and `post-webgpu.js` uses it
to obtain the `GPUDevice` for a session and for external buffer uploads. The bridge must replace that call.

## Work packages

1. **Size and latency baselines — In progress:** measure `onnxruntime-web` WebAssembly size and inference latency,
   and native inference latency, on the built-in EP while it still exists. Cover each native WebGPU EP WebAssembly
   build: the reduced Asyncify build, the JSPI build, and the full Asyncify build planned for the default bundle in the
   [JSEP to WebGPU EP migration](../../onnxruntime_web_jsep_to_webgpu_ep_migration.md). That plan's build
   configuration section records sizes of the built-in reduced and full Asyncify builds on a pinned toolchain; no
   JSPI size, latency, or plugin comparison has been recorded.
2. **Static registration core — Implemented in PR #32395:** contract-test generic static factory registration.
   Multiple static plugins in one binary are unsupported; see [Static plugin registration](#static-plugin-registration).
3. **Global lifetime contract — In progress:** inventory process-global state and implement safe ownership and
   teardown rules.
4. **Emscripten prototype — Done:** compile the plugin path statically and run it in a browser. Production ORT Web
   migration remains separate work.
5. **Gap inventory triage — Not started:** convert private-dependency findings into public API or provider-owned
   actions. Known inputs include Wasm external-data loading and the `OrtGetWebGpuDevice` host call.
6. **Browser bridge — Not started:** specify and prototype object and lifetime exchange, replacing
   `OrtGetWebGpuDevice`.
7. **Parity and retirement — In progress:** run the existing suite through the plugin path and remove the built-in
   EP from `onnxruntime-web` after ORT Web parity is demonstrated. Removing the built-in EP from other consumers is
   owned by the
   [Built-in EP consumer migration](../builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md)
   workstream.

Packages 1 through 6 can proceed largely in parallel, and removing the built-in EP waits for their convergence. That
ordering matters for the baselines in particular: the built-in EP is the comparison, so once package 7 removes it
the numbers can no longer be captured.

## Interfaces with other workstreams

### Provider isolation and repository migration

- The `provider-isolation` workstream supplies concrete private-dependency findings.
- This workstream supplies the public plugin EP API headers and static host-registration contract.
- The `provider-isolation` workstream produces the static and shared libraries consumed by parity tests.

### Test ownership and operator conformance

- The `test-conformance` workstream supplies the EP op conformance suite, which runs against the shared plugin. It
  defers static and browser hosts, so `onnxruntime-web` parity of the static form rests on the browser tests in this
  workstream's parity work.
- The workstreams agree how the suite runs statically registered EPs if a static host is added later.
- Contract tests for generic plugin infrastructure remain in ORT.

## Completion criteria

- Static and dynamic WebGPU EP builds use the same provider implementation and public API boundary.
- Factory release and environment teardown do not release process-global state owned or used by ORT.
- The static WebGPU EP does not shut down host-owned protobuf or logging state.
- A model executes on the WebGPU EP through static registration in `onnxruntime-web`.
- Existing plugin-path tests are blocking and detect fallback.
- All required private-runtime interactions have a documented public API or provider-owned replacement.
- Browser object ownership and lifecycle are documented and tested.
- Each native WebGPU EP WebAssembly build retains required plugin infrastructure within accepted size budgets, measured
  against the baselines established before the work begins.
- Inference latency stays within an accepted tolerance of the same baselines, for both static plugin registration and
  the native shared-library plugin.
- The built-in WebGPU EP is removed from `onnxruntime-web`.

## Open questions
- Which private-dependency findings require a public plugin EP API addition rather than a provider-owned replacement?
- Should Wasm external-data loading be restored through a new plugin EP API, as #33937 proposed, or through a
  provider-owned mechanism?
