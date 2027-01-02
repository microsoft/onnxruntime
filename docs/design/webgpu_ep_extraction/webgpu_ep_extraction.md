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
bundle or depend on the WebGPU plugin EP package. `onnxruntime-web` is the exception because it must statically link the
provider into its WebAssembly module.

## Approach

The WebGPU EP builds today in two forms from the same sources: as the built-in EP compiled into ORT, and through the
EP API adapter as a plugin EP. The extraction has three stages:

1. **Move every consumer to the plugin EP.** `onnxruntime-web` switches to static plugin registration, since it cannot
   load a dynamic library. Every other package that ships the built-in EP moves to a separate plugin package, or drops
   the WebGPU EP by explicit decision. Once no package uses the built-in EP, its build configuration, internal
   registration, and CI lanes are removed.
2. **Code isolation.** Replace the provider's dependencies on ORT internals, including the kernel-authoring types it
   is written against, so that it builds standalone against the public plugin EP API in `plugin-ep-webgpu/`. Those
   types are what the built-in EP is built on, so the built-in EP must already be gone; this is why stage 1 must finish
   first.
3. **Source transfer.** Copy the independently buildable staging root, with its history, to the WebGPU EP repository,
   and switch ORT to consuming a pinned revision. This waits on test coverage being preserved: generic operator tests
   through the EP op conformance suite, and provider-specific tests through relocation.

Tests, the repository scaffold, and other preparation proceed alongside these stages.

## Guiding principles

- Use the public plugin EP interface (`OrtApi`, `OrtEpApi`, `OrtEpFactory`, and `OrtEp`) as the only runtime boundary
  between ORT and the WebGPU EP.
- Use the same provider implementation for dynamically loaded and statically linked builds.
- Keep the WebGPU EP independently buildable, testable, versioned, and releasable.
- A normal kernel change should be developed, tested, reviewed, and released in the WebGPU EP repository alone.
- Do not create an undocumented cross-repository C++ interface to private ORT implementation code.
- Treat copied ORT helpers as forks owned by the WebGPU EP. Preserve provenance and license, but do not keep the copies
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
| EP API adapter | Headers under `include/onnxruntime/ep/adapter/` that let kernels written against ORT's internal kernel-authoring types build as a plugin EP. Code isolation removes the WebGPU EP's dependence on it |
| Staging root | `plugin-ep-webgpu/`, the in-tree directory the provider is consolidated into before the source transfer |
| WebGPU EP repository | The separate repository the WebGPU EP moves to |
| Code isolation | Replacing the provider's dependencies on ORT internals so that it builds standalone against the public plugin EP API. It requires that no package still uses the built-in EP |
| Source transfer | Copying the staging root, with its history, to the WebGPU EP repository, and switching ORT to a pinned WebGPU EP revision |

The WebGPU EP build modes are:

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
| `provider-isolation` | [Provider isolation and repository migration](provider_isolation_and_repository_migration/provider_isolation_and_repository_migration_workstream.md) | The WebGPU EP's code, dependencies, tests, and plugin packaging are consolidated under `plugin-ep-webgpu/` and then move to an independent repository; every provider-specific test has an owner and keeps its coverage |
| `test-conformance` | [Test ownership and operator conformance](test_ownership_and_conformance/test_ownership_and_conformance_workstream.md) | Generic operator tests move to a portable EP op conformance suite that protects the external provider, without losing existing coverage |
| `builtin-ep-consumer-migration` | [Built-in EP consumer migration](builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md) | Every package other than `onnxruntime-web` that ships the built-in EP moves to a separate plugin package or drops the WebGPU EP by explicit decision, without regressing current users |

## Related work

The [ORT Web JSEP to WebGPU EP migration](../onnxruntime_web_jsep_to_webgpu_ep_migration.md) replaces the deprecated
JSEP compute path in `onnxruntime-web` with the native WebGPU EP. The two efforts do not gate each other, but that
migration determines which `onnxruntime-web` bundles use the provider being extracted.

## Consumer dispositions

Every consumer that receives the WebGPU EP today needs a recorded disposition before the built-in EP is removed from
ORT. Hosts that can load a dynamic library get the WebGPU EP from a separate plugin package, and core ORT packages do
not bundle or depend on it. `onnxruntime-web` is the only host that statically links the plugin.

| Consumer or package | Disposition |
| --- | --- |
| `onnxruntime-web` | Consume a pinned external WebGPU EP source revision through static plugin registration |
| Python plugin package (`onnxruntime-ep-webgpu`) | Move the existing plugin package and packaging pipeline |
| NuGet plugin package (`Microsoft.ML.OnnxRuntime.EP.WebGpu`) | Move the existing plugin package and packaging pipeline |
| Foundry Local plugin zips | Move with the plugin packaging pipeline |
| Other packages that ship the built-in EP | Move to a separate plugin package, or drop the WebGPU EP by explicit decision. Inventoried in [Built-in EP consumer migration](builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md) |

Dropping a consumer requires an explicit compatibility decision rather than silently removing support.

## Sequencing

Most work proceeds concurrently. The main dependencies are:

```mermaid
graph LR
    A[plugin-boundary:<br/>ORT Web on static plugin registration] --> R[provider-isolation:<br/>built-in EP removal]
    N[builtin-ep-consumer-migration:<br/>other consumers off the built-in EP] --> R
    R --> B[provider-isolation:<br/>code isolation and standalone build]
    B --> C[provider-isolation:<br/>source transfer]
    D[test-conformance:<br/>WebGPU parity gate] --> C
    T[provider-isolation:<br/>provider-specific tests] --> C
    E[provider-isolation:<br/>repository and CI scaffold] --> C
```

The stages are described in [Approach](#approach). Other convergence points between workstreams:

- The plugin EP already uses only the public API at runtime, so most private dependencies are code that provider
  isolation copies or replaces. The remaining runtime gaps are specific to `onnxruntime-web`, and some may need a new
  public plugin EP API, which must ship in an ORT release before the provider can build against it.
- Source transfer waits on two test gates: the `test-conformance` WebGPU parity gate for generic operator tests, and
  the `provider-isolation` gate for provider-specific tests.
- Built-in EP consumer migration consumes generic plugin loading from ORT and native WebGPU EP artifacts from the
  provider, and adds the plugin packages its consumers need. Those packages live under `plugin-ep-webgpu/` and go to
  the WebGPU EP repository with the rest of the staging root.

## Status

Last reviewed: 2026-12-29. Each workstream document has the details.

| Workstream | Status |
| --- | --- |
| `plugin-boundary` | In progress. Static plugin registration is implemented. `onnxruntime-web` still ships the built-in EP. Browser runs on the static plugin have only been local prototypes. |
| `provider-isolation` | Not started. |
| `test-conformance` | In progress. The conformance infrastructure runs in CI, and generic test migration has begun. |
| `builtin-ep-consumer-migration` | Not started, apart from the macOS NuGet binaries, which drop the built-in EP starting with 1.33. `onnxruntime-web` is tracked under `plugin-boundary`. |

## Success criteria

These are the outcomes that show the whole effort is complete:

- Static and shared builds execute the same provider implementation through the public plugin EP API. The shared
  plugin passes the EP op conformance suite, and `onnxruntime-web` browser tests exercise the static form.
- The ORT repository retains provider integration shims only, and no longer contains WebGPU EP implementation, build,
  or packaging inputs.
- The WebGPU EP repository owns the EP's code, dependencies, tests, packages, and releases.
- ORT updates its pinned WebGPU EP revision through a routine dependency update.
- Supported consumers keep their functionality, and inference performance on the plugin path stays within an accepted
  tolerance of the current built-in EP. `onnxruntime-web` additionally stays within its WebAssembly size budget.
- Native ORT packages remain usable without installing the WebGPU EP.
- Users of every package that shipped the built-in EP have a documented and tested migration path, or an explicit
  decision to drop the WebGPU EP from that package.
- Compatibility failures produce clear build-time or registration-time diagnostics.
