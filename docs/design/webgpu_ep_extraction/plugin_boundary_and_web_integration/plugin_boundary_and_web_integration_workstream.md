# Workstream `plugin-boundary`: Plugin Boundary and Web/Wasm Integration

Status: In progress. Generic static plugin EP registration is implemented in PR #32395, and WebGPU can be built
through it with `--use_webgpu static_plugin`. ORT Web migration and the remaining lifetime work are outstanding.

[WebGPU EP extraction overview](../webgpu_ep_extraction.md)

## Objective

Make the public plugin EP interface the only runtime boundary between ONNX Runtime (ORT) and the WebGPU EP.

The same WebGPU provider implementation must work in two linkage modes:

| Host | Linkage | Factory discovery |
| --- | --- | --- |
| Native ORT | Shared plugin library | Runtime symbol lookup |
| `onnxruntime-web` | Static library | Direct factory registration |

Static linking is used only for `onnxruntime-web`, which cannot load a dynamic library. Other hosts load the shared
plugin library.

This workstream owns the generic ORT infrastructure and host integration needed to make those modes equivalent. It
does not own WebGPU kernels, Dawn, shader tooling, or the provider's standalone build and release system.

## Desired end state

- WebGPU implements `OrtEpFactory` and `OrtEp` once.
- Dynamic and static linkage differ only in factory discovery, symbol visibility, and lifetime wiring.
- No WebGPU path reaches into `IExecutionProvider`, `OpKernel`, `Tensor`, `KernelRegistry`, or other private ORT
  interfaces.
- `onnxruntime-web` registers the statically linked factory through a generic ORT facility.
- Browser objects cross a narrow, documented boundary with explicit ownership and lifetime rules.
- Native hosts can load WebGPU as an optional plugin without core ORT packages depending on it.
- The built-in WebGPU EP is removed after parity is demonstrated.

## Generic static plugin registration

The static plugin facility accepts linked factory entry points and reuses the existing dynamic plugin path after
library loading and symbol lookup.

The design must address:

- Unique internal entry-point names when multiple static plugins are linked.
- Factory, device, allocator, data-transfer, and process-global lifetimes.
- Registration timing relative to environment creation.
- Cleanup when there is no dynamic-library unload event.
- Reduced and extended-minimal builds.
- Dead-code elimination for statically linked providers.
- Diagnostics for incompatible or duplicate registrations.

The facility must be generic. Validation with a non-WebGPU test plugin is deferred: WebGPU is currently the only
statically linked plugin EP, so this is tracked as a test gap rather than a completed criterion.

The detailed design and validation summary are in
[Static Plugin EP Registration](static_plugin_ep_registration_design.md).

## Process-global ownership and teardown

Static registration removes the dynamic-library unload boundary. In the shared plugin, `ReleaseEpFactory` cleans up
process-global state: it clears the global WebGPU contexts and kernel-registry caches, destroys the global logger
wrapper, and shuts down protobuf. In a statically linked process, state the host owns must survive that call.

Before static WebGPU parity is considered complete, classify every process-global subsystem as:

- Factory-owned and released with the factory.
- Host-owned and never finalized by the provider.

Current state:

- Protobuf is host-owned. Its shutdown is compiled out of static builds, as decided in D3 of
  [Static Plugin EP Registration](static_plugin_ep_registration_design.md).
- The WebGPU contexts, kernel-registry caches, and logger wrapper are released by `ReleaseEpFactory` in both linkage
  modes. Confirm that they are factory-owned in the static build, meaning that nothing outside the provider uses them.

Static registration creates one WebGPU factory per environment, during `OrtEnv` creation. Teardown must still handle a
factory being released and later replaced:

- **Environment recreation:** after the environment is released, a new environment creates a new factory, which must
  reinitialize everything the previous release cleared. This is untested.
- **Unregistration:** `UnregisterExecutionProviderLibrary` accepts the static registration and releases the factory
  while the environment, and possibly sessions using the provider, stay alive. The provider cannot be registered again
  until the environment is recreated. The intended behavior is undecided.
- **Partial initialization failure:** state created before a failure must be released without affecting a later
  attempt.
- **Browser worker and process exit:** teardown must be safe when a worker or the process ends.
- **Logging:** releasing the provider's logger wrapper must not invalidate the host logger.

Multiple statically linked plugin EPs in one binary are a known limitation and are not supported. Plugins built on the
EP API adapter would share header-defined globals such as the adapter's default logger, so releasing one plugin's
factory would destroy state the other uses.

`ReleaseEpFactory` must release only state whose ownership and last-user condition are established. A prototype that
executes correctly but retains unsafe dynamic cleanup behavior does not satisfy static parity.

## WebGPU plugin-path parity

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

Provider-isolation work will identify uses of private ORT interfaces. Each finding should be resolved by:

1. An existing public `OrtApi` or `OrtEpApi` operation.
2. A public plugin EP API addition when a confirmed gap represents a stable runtime boundary useful beyond WebGPU.
3. A WebGPU-owned helper or replacement in the `provider-isolation` workstream.

Stable API additions have a high compatibility cost. Convenience helpers and provider implementation details should
not be moved into ORT's public API merely to simplify extraction.

Likely investigation areas include:

- External-data loading in WebAssembly.
- Graph and model information needed during capability discovery or compilation.
- Device tensors and externally owned buffers.
- Reduced-operator configuration.
- Logging, threading, allocators, and data transfer.
- Environment and process-global initialization.
- Setting EP default configuration before a session exists, equivalent to the existing `SetCurrentGpuDeviceId`.

The adapter's own `Missing parts` section in `onnxruntime/core/providers/webgpu/ep/README.md` is authoritative input
to this inventory rather than speculation. It records two gaps: WebGPU cleanup, which the process-global ownership
and teardown work covers, and EP default configuration, which is missing for hosts that do not expose environment
configuration.

## Browser/Wasm bridge

Define the smallest stable interface needed to pass JavaScript-owned WebGPU objects between ORT Web and the provider.

The ORT repository should retain generic Wasm module assembly, JavaScript package behavior, and ORT lifecycle wiring.
The provider repository should own WebGPU-specific behavior. The boundary must define:

- `GPUDevice` and `GPUBuffer` representation.
- Ownership, reference, and destruction rules.
- Threading and async behavior.
- Device-loss propagation.
- Validation and error reporting.
- Compatibility with JavaScript and Emscripten changes.

The bridge should not expose unrelated ORT private implementation details.

## Work packages

1. **Size and latency baselines — In progress:** measure `onnxruntime-web` WebAssembly size and inference latency,
   and native inference latency, on the built-in EP while it still exists. Cover each native WebGPU WebAssembly
   build: the reduced Asyncify build (`/webgpu`), the JSPI build (`/jspi`), and the full Asyncify build planned as the
   default bundle in the
   [JSEP to WebGPU EP migration](../../onnxruntime_web_jsep_to_webgpu_ep_migration.md).
2. **Static registration core — Implemented in PR #32395:** contract-test generic static factory registration.
   Multiple static plugins in one binary are unsupported; see
   [Process-global ownership and teardown](#process-global-ownership-and-teardown).
3. **Global lifetime contract — In progress:** inventory process-global state and implement safe ownership and
   teardown rules.
4. **Emscripten prototype — Done:** compile the plugin path statically and run it in a browser. Production ORT Web
   migration remains separate work.
5. **Gap inventory triage — Not started:** convert private-dependency findings into public API or provider-owned
   actions.
6. **Browser bridge — Not started:** specify and prototype object and lifetime exchange.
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

- Static and dynamic WebGPU builds use the same provider implementation and public API boundary.
- Factory release and environment teardown do not release process-global state owned or used by ORT.
- An environment using static WebGPU can be torn down, recreated, and used again in the same process.
- Static WebGPU does not shut down host-owned protobuf or logging state.
- A WebGPU model executes through static registration in `onnxruntime-web`.
- Existing plugin-path tests are blocking and detect fallback.
- All required private-runtime interactions have a documented public API or provider-owned replacement.
- Browser object ownership and lifecycle are documented and tested.
- Each native WebGPU WebAssembly build retains required plugin infrastructure within accepted size budgets, measured
  against the baselines established before the work begins.
- Inference latency stays within an accepted tolerance of the same baselines, for both static plugin registration and
  the native shared-library plugin.
- The built-in WebGPU EP is removed from `onnxruntime-web`.

## Resolved decisions

- Should static factories be registered before environment creation, or through environment construction options?
  Neither. ORT core registers them during `OrtEnv` creation, after the environment is constructed and published.
  See [Static Plugin EP Registration](static_plugin_ep_registration_design.md).

## Open questions
- Which private-dependency findings require a public plugin EP API addition rather than a provider-owned replacement?
- What should unregistering a statically linked plugin EP do: be rejected, be documented as unsupported, or be
  supported until the environment is recreated?
