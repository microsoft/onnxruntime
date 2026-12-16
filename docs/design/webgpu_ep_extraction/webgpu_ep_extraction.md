# WebGPU EP Repository Extraction

Status: Working plan

This overview and the workstream documents it links define objectives, ownership, sequencing, and gates.
Implementation detail such as dependency inventories, staging-root layout, and test classification is produced by the
work packages themselves rather than specified here.

## Goal

Move the WebGPU Execution Provider (EP) into its own repository without making ongoing WebGPU EP development slower or
more fragile.

The new repository should own the WebGPU EP implementation, dependencies, tests, optional plugin packages, release
process, and development workflow. ONNX Runtime (ORT) should consume versioned WebGPU EP artifacts or source rather
than remain the implementation repository.

The WebGPU EP remains optional for native ORT consumers. Core ORT packages should support plugin loading but must not
bundle or depend on the WebGPU plugin package. `onnxruntime-web` is the exception because it must statically link the
provider into its WebAssembly module.

## Guiding principles

- Use the public plugin EP interface (`OrtApi`, `OrtEpApi`, `OrtEpFactory`, and `OrtEp`) as the only runtime boundary
  between ORT and the WebGPU EP.
- Use the same provider implementation for dynamically loaded and statically linked builds.
- Keep the WebGPU EP independently buildable, testable, versioned, and releasable.
- A normal kernel change should be developed, tested, reviewed, and released in the WebGPU repository alone.
- Do not create an undocumented cross-repository C++ interface to private ORT implementation code.
- Treat copied ORT helpers as WebGPU-owned forks. Preserve provenance and license, but do not keep the copies
  synchronized with ORT. A plugin EP is responsible for the correctness of its own implementation, whether or not
  that implementation started from ORT-provided utility code.
- Keep cross-repository integration reproducible through pinned versions, compatibility checks, and CI.
- Preserve existing tested behavior and supported consumers throughout the move.

## Terminology

| Term | Meaning |
| --- | --- |
| Plugin EP API | The public ORT API used to implement a plugin EP: `OrtApi`, `OrtEpApi`, `OrtEpFactory`, and `OrtEp` |
| Built-in EP | The WebGPU EP compiled into the ORT binary as an internal execution provider |
| Plugin EP | The WebGPU EP built on the plugin EP API, either as a shared library loaded at runtime or statically linked into the host |
| EP API adapter | Headers under `include/onnxruntime/ep/adapter/` that let the existing WebGPU kernels, written against ORT's internal kernel-authoring types, build as a plugin EP. Code isolation retires it |
| Staging root | `plugin-ep-webgpu/`, the in-tree directory the provider is consolidated into before the move |

The WebGPU build modes are:

| Build option | Result | Used today by |
| --- | --- | --- |
| `--use_webgpu` | Built-in EP | `onnxruntime-web` and the packages listed in [Built-in EP consumer migration](builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md) |
| `--use_webgpu shared_lib` | Plugin EP shared library | The Python and NuGet plugin packages and the Foundry Local zips |
| `--use_webgpu static_plugin` | Plugin EP statically linked into ORT | CI only; intended for `onnxruntime-web` |

## Workstreams

The effort is divided into four workstreams:

| Identifier | Workstream | Primary outcome |
| --- | --- | --- |
| `plugin-boundary` | [Plugin boundary and Web/Wasm integration](plugin_boundary_and_web_integration/plugin_boundary_and_web_integration_workstream.md) | Static and dynamic builds use the same public plugin EP boundary, including the ORT Web browser bridge |
| `provider-isolation` | [Provider isolation and repository migration](provider_isolation_and_repository_migration/provider_isolation_and_repository_migration_workstream.md) | WebGPU-owned code, dependencies, tests, and plugin packaging are consolidated under `plugin-ep-webgpu/` and then move to an independent repository; every provider-specific test has an owner and keeps its coverage |
| `test-conformance` | [Test ownership and operator conformance](test_ownership_and_conformance/test_ownership_and_conformance_workstream.md) | Generic operator tests move to a portable EP op conformance suite that protects the external provider, without losing existing coverage |
| `builtin-ep-consumer-migration` | [Built-in EP consumer migration](builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md) | Every package other than `onnxruntime-web` that ships the built-in EP moves to a separate plugin package or drops WebGPU by explicit decision, without regressing current users |

The detailed static plugin EP registration design is in
[Static Plugin EP Registration](plugin_boundary_and_web_integration/static_plugin_ep_registration_design.md).

The detailed reusable conformance-suite design is in
[Execution Provider Operator Conformance Suite](test_ownership_and_conformance/ep_operator_conformance_design.md).

## Related work

Two adjacent efforts target `onnxruntime-web` and are independent of this one:

- [ORT Web JSEP to WebGPU EP migration](../onnxruntime_web_jsep_to_webgpu_ep_migration.md), with the user-facing
  [JSEP deprecation notice](../../JSEP_Deprecation.md), replaces the deprecated JSEP TypeScript compute path with the
  native WebGPU EP.
- [ORT Web WebGL backend removal](../onnxruntime_web_remove_webgl_backend.md) retires the WebGL backend.

Neither effort gates this extraction, and this extraction does not gate them. `onnxruntime-web` includes the WebGPU
EP in some form regardless of when JSEP is removed, and both implementations register under the same `webgpu` backend
key, so changing which one a bundle ships requires no consumer source change.

The efforts interact in one place: while both implementations coexist, the browser CI lanes are
implementation-specific even though the tests are not, so a passing default-bundle lane says nothing about the
provider being extracted. This is handled in
[Test ownership and operator conformance](test_ownership_and_conformance/test_ownership_and_conformance_workstream.md).

## Consumer dispositions

Every consumer that receives WebGPU today needs a recorded disposition before the built-in EP is removed from ORT.
Hosts that can load a dynamic library get WebGPU from a separate plugin package, and core ORT packages do not bundle
or depend on it. `onnxruntime-web` is the only host that statically links the plugin.

| Consumer or package | Disposition |
| --- | --- |
| `onnxruntime-web` | Consume a pinned external WebGPU source revision through static plugin registration |
| Python plugin package (`onnxruntime-ep-webgpu`) | Move the existing plugin package and packaging pipeline |
| NuGet plugin package (`Microsoft.ML.OnnxRuntime.EP.WebGpu`) | Move the existing plugin package and packaging pipeline |
| Foundry Local plugin zips | Move with the plugin packaging pipeline |
| Other packages that ship the built-in EP | Move to a separate plugin package, or drop WebGPU by explicit decision. Inventoried in [Built-in EP consumer migration](builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md) |

Dropping a consumer requires an explicit compatibility decision rather than silently removing support.

## Sequencing

Most work proceeds concurrently, but one sequence determines the end date:

```mermaid
graph LR
    A[plugin-boundary:<br/>ORT Web on static plugin registration] --> B[provider-isolation:<br/>code isolation and standalone build]
    N[builtin-ep-consumer-migration:<br/>other consumers off the built-in EP] --> B
    M[provider-isolation:<br/>staging-root move] --> B
    B --> C[provider-isolation:<br/>source transfer]
    D[test-conformance:<br/>WebGPU parity gate] --> C
    T[provider-isolation:<br/>provider-specific tests] --> C
    E[provider-isolation:<br/>repository and CI scaffold] --> C
```

Code isolation replaces the internal kernel-authoring types the provider is written against, which retires the EP API
adapter. After that, the provider can be built only as a plugin EP, and the built-in EP build goes away. Every
consumer must already be off the built-in EP by then: `onnxruntime-web` through static plugin registration, and the
other consumers through separate plugin packages. Moving the sources into the staging root is not blocked by either;
removing the adapter is. Source transfer then waits on the staging root being independently buildable.

The other convergence points between workstreams:

- Provider isolation identifies private dependencies. A dependency becomes public API work only when an existing
  public API cannot express a necessary, stable runtime interaction and the proposed addition meets the high bar for
  a permanent plugin EP API. Such an addition has to ship in an ORT release before the provider can build against it,
  so it can extend isolation.
- Source transfer waits on two test gates: the `test-conformance` WebGPU parity gate for generic operator tests, and
  the `provider-isolation` gate for provider-specific tests.
- Built-in EP consumer migration consumes generic plugin loading from ORT and native WebGPU artifacts from the
  provider, and adds the plugin packages its consumers need. Packages added before source transfer move with the rest
  of the plugin packaging.

## Success criteria

These are the outcomes that show the whole effort is complete:

- Static and shared builds execute the same provider implementation through the public plugin EP API. The shared
  plugin passes the EP op conformance suite, and `onnxruntime-web` browser tests exercise the static form.
- The ORT repository retains provider integration shims only, and no longer contains WebGPU EP implementation, build,
  or packaging inputs.
- The external repository owns WebGPU code, dependencies, tests, packages, and releases.
- ORT updates its pinned WebGPU revision through a routine dependency update.
- Supported consumers keep their functionality, and inference performance on the plugin path stays within an accepted
  tolerance of the current built-in EP. `onnxruntime-web` additionally stays within its WebAssembly size budget.
- Native ORT packages remain usable without installing WebGPU.
- Users of every package that shipped the built-in EP have a documented and tested migration path, or an explicit
  decision to drop WebGPU from that package.
- Compatibility failures produce clear build-time or registration-time diagnostics.
