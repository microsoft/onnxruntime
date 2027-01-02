# Workstream `builtin-ep-consumer-migration`: Built-in EP Consumer Migration

Status: Working plan

[WebGPU EP extraction overview](../webgpu_ep_extraction.md)

## Objective

For every package that ships the built-in WebGPU EP, other than `onnxruntime-web`, provide it through a separately
installed plugin package instead, or drop it by explicit decision, so that the built-in EP build can be removed.

`onnxruntime-web` also stops using the built-in EP, but it is out of scope here. It cannot load a dynamic library, so
it statically links the plugin instead. Its migration is owned by the
[Plugin boundary and Web/Wasm integration](../plugin_boundary_and_web_integration/plugin_boundary_and_web_integration_workstream.md)
workstream.

This is a required extraction workstream, not optional new consumer enablement. The `provider-isolation` workstream
removes the built-in EP build before code isolation, and it cannot do so while any consumer still ships the
built-in EP.

## Principles

- A host that can load a dynamic library gets the WebGPU EP from a separate plugin package. Core ORT packages do not
  bundle or depend on the WebGPU EP.
- Static linking of the plugin is used only for `onnxruntime-web`.
- Removing the WebGPU EP from a consumer, rather than replacing it, requires an explicit compatibility decision.
- Deprecated packages with the built-in WebGPU EP are retired rather than converted into plugin-dependent packages.

## When a consumer is migrated

A consumer whose built-in EP is replaced is migrated when:

1. Its language binding can register a plugin EP library and select the plugin's devices through a generic API,
   without code specific to the WebGPU EP.
2. A WebGPU plugin EP package for its ecosystem is released and passes installation and execution tests on the agreed
   platforms.
3. Its packaging no longer builds the built-in EP.
4. Public API specific to the WebGPU EP in its binding is deprecated.
5. Existing users have migration documentation and a supported transition period.

The transition period is to be decided per consumer. It may overlap with the built-in EP, shipping both the plugin
package and the built-in EP for one or more releases before the built-in EP is removed, or it may follow a switch in a
single release. Code isolation cannot start until every consumer has stopped shipping the built-in EP, so any overlap
delays it, and the longest overlap is on the critical path.

Creating the plugin packages is in scope, because a consumer is not migrated until its replacement exists. The Python
(`onnxruntime-ep-webgpu`) and NuGet (`Microsoft.ML.OnnxRuntime.EP.WebGpu`) plugin packages already exist. New plugin
packages are built from the in-tree `--use_webgpu shared_lib` build and live under `plugin-ep-webgpu/` with the
existing ones, so they go to the WebGPU EP repository with the rest of the staging root.

## Consumer inventory

| Consumer | Built-in WebGPU EP today | Plugin registration in the binding | Disposition |
| --- | --- | --- | --- |
| `onnxruntime-node` | Windows x64 and arm64, Linux x64, macOS arm64 | Not available | Replace with an npm plugin package; see [Node](#node) |
| Java | macOS arm64 native library in the JAR | `OrtEnvironment.registerExecutionProviderLibrary` | Not yet decided; see [Java and Android](#java-and-android) |
| Android full AAR | Included by the default full AAR build | Java API | Not yet decided; see [Java and Android](#java-and-android) |
| `Microsoft.ML.OnnxRuntime` NuGet on Android | Included unintentionally, through the full AAR it packages | C# API | Drop the built-in EP. The NuGet package uses the same full AAR as the Android full AAR row, so this needs either that AAR to drop the built-in EP too or a separate AAR for NuGet. A replacement needs Android support in the NuGet plugin EP package, which is outstanding work |
| macOS native package | `onnxruntime-osx-arm64` archive | C API | Not yet decided; see [macOS native package](#macos-native-package) |
| macOS native NuGet binaries | Through 1.32 | C# API | Dropped starting with 1.33; the WebGPU EP comes from the NuGet plugin package |
| Python `onnxruntime-webgpu` | Publication has stopped | — | Retired; do not resurrect it or convert it into a plugin-dependent package |

Hosts that do not ship the WebGPU EP today, such as the Apple `.framework` build, are outside this inventory. Adding one
is a separate decision and is not an extraction prerequisite.

Keep the inventory current as packages change.

## Node

### Current state

`onnxruntime-node` currently:

- Includes the WebGPU EP in its Windows x64 and arm64, Linux x64, and macOS arm64 binaries.
- Recognizes the `"webgpu"` execution provider through compile-time provider-specific code.
- Accepts WebGPU EP provider options.
- Supports WebGPU buffer interoperability.
- Uses a singleton native `Ort::Env`; JavaScript callers do not create independent ORT environment instances.

Removing the provider from these binaries changes an existing, although experimental, capability and requires an
explicit compatibility and package transition.

### Desired end state

- The Node ORT host does not compile, bundle, or depend on the WebGPU EP implementation.
- Node can register optional plugin EP libraries through a generic API.
- A separately installable WebGPU plugin EP package supplies supported platform-specific plugin artifacts.
- Existing WebGPU EP provider options and buffer interoperability continue to work.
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
- How GPU-buffer inputs and outputs get the EP's memory info without the binding's current hard-coded WebGPU memory
  name and device ID.

### WebGPU EP npm package

Add an npm package that:

- Contains or installs the appropriate native WebGPU plugin EP artifact for each supported platform and architecture.
- Exposes a small helper that resolves and registers the artifact through the generic Node API.
- Does not require code specific to the WebGPU EP in the Node ORT binding.
- Declares compatibility independently from the ORT package version.
- Produces clear unsupported-platform and compatibility errors.
- Follows the same signing, provenance, and release requirements as comparable ORT packages.

The exact package name is open.

### Core package transition

Two primary package strategies remain under consideration:

| Strategy | Advantages | Costs and risks |
| --- | --- | --- |
| Keep `onnxruntime-node` as the core host and remove the bundled WebGPU EP in a major-version transition | Preserves the established package name and avoids maintaining two core packages | Existing WebGPU EP users must install and register a second package; capability removal requires prominent migration guidance |
| Introduce a core-only package such as `onnxruntime-node-core` | Allows the existing `onnxruntime-node` contract to remain stable during migration and makes the optional boundary explicit | Creates a new ecosystem package, duplicates support or requires a later consolidation, and may confuse which package applications should choose |

An extended compatibility period may accompany either strategy, but indefinitely bundling the WebGPU EP is not the
target state. The decision should account for the experimental status of current WebGPU EP support, semantic-versioning
policy, download size, other built-in EPs, and maintenance cost.

### Compatibility requirements

The migration must preserve:

- Using the WebGPU EP in a session.
- Existing provider options.
- GPU-buffer input and output behavior on supported platforms.
- Node worker behavior and native library lifetime safety.
- Current supported platform coverage unless a reduction is explicitly approved.

### Tests

Required coverage includes:

- Installation of the core Node package without the WebGPU EP.
- Installation and registration of the WebGPU plugin EP package.
- Session creation and inference with CPU fallback disabled.
- Existing WebGPU EP provider options.
- GPU-buffer interoperability.
- Missing-plugin, unsupported-platform, duplicate-registration, and version-mismatch failures.
- Node worker initialization and cleanup.
- Upgrade tests for the selected package transition.

## Java and Android

- Java can already register plugin libraries through `OrtEnvironment.registerExecutionProviderLibrary`. Android
  uses the same Java API.
- `OrtProvider.WEBGPU` and `SessionOptions.addWebGPU()` are public API. `addWebGPU()` appends the EP by name, which
  works only with the built-in EP. Using the plugin EP requires adding its package and registering it, so callers
  change their code regardless. `addWebGPU()` will be deprecated in favor of generic plugin EP registration and
  device selection. Once the built-in EP is removed, it returns an error.
- A replacement needs a plugin package for each ecosystem, for example a Maven artifact with the native plugin
  libraries for Java and an AAR for Android.
- On Android, the application must be able to pass a library path that ORT's loader can resolve, including when
  native libraries are not extracted from the APK.

## macOS native package

The `onnxruntime-osx-arm64` archive includes the built-in EP in `libonnxruntime.dylib`. The same packaging build also
produces the macOS Java and Node binaries, so removing the built-in EP from it removes it from all three. Their
dispositions must be decided together, or the build must be split.

C and C++ consumers would need a native plugin archive. None is published for general use today; the Foundry Local
zips produced by the plugin packaging pipeline are specific to Foundry Local rather than a general-purpose native
package.

## Work packages

1. **Inventory and decisions:** confirm the consumer inventory and record a disposition for each consumer.
2. **Binding registration:** add generic plugin registration to bindings that lack it, starting with Node.
3. **Plugin packages:** create, release, and test a plugin package for each consumer being replaced.
4. **Public API transition:** deprecate binding API specific to the WebGPU EP.
5. **Compatibility validation:** preserve options, buffer interoperability, worker behavior, and diagnostics.
6. **Release migration:** publish packages and migration documentation, then remove the built-in EP from each
   consumer's packaging.

Consumers progress independently. Within a consumer, binding registration and the plugin package can proceed in
parallel.

## Interfaces with other workstreams

### Provider isolation and repository migration

- Packages added here live under `plugin-ep-webgpu/` and go to the WebGPU EP repository with the rest of the staging
  root.
- Removing the built-in EP build waits for `builtin-ep-consumer-migration`.

### Test ownership and operator conformance

- Package installation and host integration tests for each consumer belong to `builtin-ep-consumer-migration`.
- Portable operator cases can be reused to verify that the loaded provider executes correctly.

## Completion criteria

- Every consumer in the inventory has an approved disposition.
- Each replaced consumer's binding registers plugin EPs without compile-time code specific to the WebGPU EP.
- Each replacement plugin package is released for the agreed platforms, and its installation, execution, and
  failure-mode tests are blocking.
- Existing WebGPU EP provider options, and GPU-buffer interoperability where supported, pass against the plugin.
- Existing users have migration documentation and a supported transition window.
- No consumer in the inventory ships the built-in EP.

## Open questions

- Node:
  - Should the core host remain `onnxruntime-node` or move to a name such as `onnxruntime-node-core`?
  - What should the WebGPU EP npm package be named?
  - Should plugin registration be an explicit application call, a package helper side effect, or both?
  - How should plugin loading behave across Node worker environments?
- Java and Android: should the WebGPU EP be replaced with plugin packages or dropped?
- macOS native package: should the WebGPU EP be replaced with a native plugin archive or dropped?
- Which platforms and architectures are required for each replacement package at first release?
- For each consumer, does the transition period overlap with the built-in EP, and for how many releases? Any overlap
  delays code isolation.
