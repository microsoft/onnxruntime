# Workstream `builtin-ep-consumer-migration`: Built-in EP Consumer Migration

Status: Working plan

[WebGPU EP extraction overview](../webgpu_ep_extraction.md)

## Objective

Move every package that ships the built-in WebGPU EP, other than `onnxruntime-web`, to a separate WebGPU plugin
package, or remove WebGPU from it by explicit decision, before the built-in EP build is removed.

`onnxruntime-web` is out of scope here. It cannot load a dynamic library, so it statically links the plugin instead.
Its migration is owned by the
[Plugin boundary and Web/Wasm integration](../plugin_boundary_and_web_integration/plugin_boundary_and_web_integration_workstream.md)
workstream.

This is a required extraction workstream, not optional new consumer enablement. The `provider-isolation` workstream
removes the built-in EP build as part of code isolation, and it cannot do so while any consumer still ships the
built-in EP.

## Principles

- A host that can load a dynamic library gets WebGPU from a separate plugin package. Core ORT packages do not bundle
  or depend on WebGPU.
- Static linking of the plugin is used only for `onnxruntime-web`.
- Removing WebGPU from a consumer, rather than replacing it, requires an explicit compatibility decision.
- Deprecated packages with built-in WebGPU are retired rather than converted into plugin-dependent packages.

## Scope

A consumer whose built-in EP is replaced is migrated when:

1. Its language binding can register a plugin EP library and select the plugin's devices through a generic API,
   without WebGPU-specific code.
2. A WebGPU plugin package for its ecosystem is released and passes installation and execution tests on the agreed
   platforms.
3. Its packaging no longer builds the built-in EP.
4. WebGPU-specific public API in its binding is deprecated, removed, or reimplemented over plugin registration.
5. Existing users have migration documentation and a supported transition period.

Creating the plugin packages is in scope, because a consumer is not migrated until its replacement exists. The Python
(`onnxruntime-ep-webgpu`) and NuGet (`Microsoft.ML.OnnxRuntime.EP.WebGpu`) plugin packages already exist. Packages
added before the source transfer live under `plugin-ep-webgpu/` with them, and the `provider-isolation` workstream
moves them with the rest of the packaging. Packages added after the transfer start in the WebGPU repository.

## Consumer inventory

| Consumer | Built-in WebGPU today | Plugin registration in the binding | Disposition |
| --- | --- | --- | --- |
| `onnxruntime-node` | Windows x64 and arm64, Linux x64, macOS arm64 | Not available | Replace with an npm plugin package; see [Node](#node) |
| Java | macOS arm64 | `OrtEnvironment.registerExecutionProviderLibrary` | Not yet decided; see [Java and Android](#java-and-android) |
| Android full AAR | Included by the default full AAR build | Java API | Not yet decided; see [Java and Android](#java-and-android) |
| macOS native package | `onnxruntime-osx-arm64` archive | C API | Not yet decided; see [macOS native package](#macos-native-package) |
| macOS native NuGet binaries | No; built without WebGPU since #34173 | C# API | Done; use the WebGPU NuGet plugin package |
| Python `onnxruntime-webgpu` | Publication has stopped | — | Retired; do not resurrect it or convert it into a plugin-dependent package |

Hosts that do not ship WebGPU today, such as the Apple `.framework` build, are outside this inventory. Adding one is a
separate decision and is not an extraction prerequisite.

Keep the inventory current as packages change. Dropping WebGPU from a consumer requires an explicit compatibility
decision rather than silently removing support.

## Node

### Current state

`onnxruntime-node` currently:

- Includes WebGPU in its Windows x64 and arm64, Linux x64, and macOS arm64 binaries.
- Recognizes the `"webgpu"` execution provider through compile-time provider-specific code.
- Accepts WebGPU-specific provider options.
- Supports WebGPU buffer interoperability.
- Uses a singleton native `Ort::Env`; JavaScript callers do not create independent ORT environment instances.

Removing the provider from these binaries changes an existing, although experimental, capability and requires an
explicit compatibility and package transition.

### Desired end state

- The Node ORT host does not compile, bundle, or depend on the WebGPU implementation.
- Node can register optional plugin EP libraries through a generic API.
- A separately installable WebGPU package supplies supported platform-specific plugin artifacts.
- Existing WebGPU provider options and buffer interoperability continue to work.
- Loading errors identify missing packages, incompatible versions, unsupported platforms, and late registration.
- The mechanism supports other plugin EPs without adding provider-specific Node binding code.
- Existing users have a documented package and code migration path.

### Generic plugin loading

The Node binding should expose an API to register a plugin library before creating sessions that use it.

The current binding owns a singleton `Ort::Env`, so the initial API should register plugins with that singleton.
If Node later exposes user-created ORT environment instances, registration can be extended to those instances.

The API should define:

- Whether registration is explicit or may also be triggered by a package helper.
- Required ordering relative to ORT initialization and session creation.
- Library lifetime and cleanup across Node worker environments.
- Duplicate registration behavior.
- Error handling for incompatible plugin and ORT versions.
- How provider names and options become visible to session creation.
- How a package safely resolves its platform-specific native library.

### WebGPU npm package

Add an npm package that:

- Contains or installs the appropriate native WebGPU plugin artifact for each supported platform and architecture.
- Exposes a small helper that resolves and registers the artifact through the generic Node API.
- Does not require WebGPU-specific code in the Node ORT binding.
- Declares compatibility independently from the ORT package version.
- Produces clear unsupported-platform and compatibility errors.
- Follows the same signing, provenance, and release requirements as comparable ORT packages.

The exact package name is open.

### Core package transition

Two primary package strategies remain under consideration:

| Strategy | Advantages | Costs and risks |
| --- | --- | --- |
| Keep `onnxruntime-node` as the core host and remove bundled WebGPU in a major-version transition | Preserves the established package name and avoids maintaining two core packages | Existing WebGPU users must install and register a second package; capability removal requires prominent migration guidance |
| Introduce a core-only package such as `onnxruntime-node-core` | Allows the existing `onnxruntime-node` contract to remain stable during migration and makes the optional boundary explicit | Creates a new ecosystem package, duplicates support or requires a later consolidation, and may confuse which package applications should choose |

An extended compatibility period may accompany either strategy, but indefinitely bundling WebGPU is not the target
state. The decision should account for the experimental status of current WebGPU support, semantic-versioning policy,
download size, other built-in EPs, and maintenance cost.

### Compatibility requirements

The migration must preserve:

- Session creation using the `"webgpu"` provider name or a clearly documented replacement.
- Existing provider options.
- GPU-buffer input and output behavior on supported platforms.
- Node worker behavior and native library lifetime safety.
- Current supported platform coverage unless a reduction is explicitly approved.
- Clear detection of ORT/plugin version incompatibility.

### Tests

Required coverage includes:

- Installation of the core Node package without WebGPU.
- Installation and registration of the WebGPU plugin package.
- Session creation and inference with CPU fallback disabled.
- Existing WebGPU provider options.
- GPU-buffer interoperability.
- Missing-plugin, unsupported-platform, duplicate-registration, and version-mismatch failures.
- Node worker initialization and cleanup.
- Upgrade tests for the selected package transition.

## Java and Android

- Java can already register plugin libraries through `OrtEnvironment.registerExecutionProviderLibrary`. Android
  uses the same Java API.
- `OrtProvider.WEBGPU` and `SessionOptions.addWebGPU()` are public API. `addWebGPU()` appends the EP by name, which
  works only with the built-in EP. Decide whether to deprecate it or reimplement it over plugin registration and
  device selection.
- A replacement needs a plugin package for each ecosystem, for example a Maven artifact with the native plugin
  libraries for Java and an AAR for Android.
- On Android, the application must be able to obtain a file system path to the plugin library for registration,
  including when native libraries are not extracted from the APK.

## macOS native package

The `onnxruntime-osx-arm64` archive includes the built-in EP in `libonnxruntime.dylib`. The same packaging build also
produces the macOS Java and Node binaries, so their transitions are coordinated.

C and C++ consumers would need a native plugin archive. None is published for general use today; the Foundry Local
zips produced by the plugin packaging pipeline are packaged for Foundry Local.

## Work packages

1. **Inventory and decisions:** confirm the consumer inventory and record a disposition for each consumer.
2. **Binding registration:** add generic plugin registration to bindings that lack it, starting with Node.
3. **Plugin packages:** create, release, and test a plugin package for each consumer being replaced.
4. **Public API transition:** deprecate, remove, or reimplement WebGPU-specific binding API.
5. **Compatibility validation:** preserve options, buffer interoperability, worker behavior, and diagnostics.
6. **Release migration:** publish packages and migration documentation, then remove the built-in EP from each
   consumer's packaging.

Consumers progress independently. Within a consumer, binding registration and the plugin package can proceed in
parallel once the native plugin artifact contract is known.

## Interfaces with other workstreams

### Plugin boundary and Web/Wasm integration

- Reuses ORT's generic dynamic plugin registration and compatibility behavior.
- Does not depend on the static WebAssembly registration path. `onnxruntime-web` is owned by that workstream.

### Provider isolation and repository migration

- Consumes versioned native shared WebGPU plugin artifacts.
- Packages added here before the source transfer move with the rest of the plugin packaging.
- Coordinates platform naming, signing, compatibility metadata, and release timing.
- Removing the built-in EP build waits for this workstream.

### Test ownership and operator conformance

- Package installation and host integration tests for each consumer belong to this workstream.
- Portable operator cases can be reused to verify that the loaded provider executes correctly.

## Completion criteria

- Every consumer in the inventory has an approved disposition.
- Each replaced consumer's binding registers plugin EPs without WebGPU-specific compile-time code.
- Each replacement plugin package is released for the agreed platforms, and its installation, execution, and
  failure-mode tests are blocking.
- Existing WebGPU provider options, and GPU-buffer interoperability where supported, pass against the plugin.
- Existing users have migration documentation and a supported transition window.
- No consumer other than `onnxruntime-web` ships the built-in EP.

## Open questions

- Node:
  - Should the core host remain `onnxruntime-node` or move to a name such as `onnxruntime-node-core`?
  - What should the WebGPU npm package be named?
  - Should plugin registration be an explicit application call, a package helper side effect, or both?
  - How should plugin loading behave across Node worker environments?
- Java and Android: should WebGPU be replaced with plugin packages or dropped, and what happens to `addWebGPU()`?
- macOS native package: should WebGPU be replaced with a native plugin archive or dropped?
- Which platforms and architectures are required for each replacement package at first release?
- How long should each compatibility or deprecation period last?
