# Workstream `provider-isolation`: Provider Isolation and Repository Migration

Status: Working plan

[WebGPU EP extraction overview](../webgpu_ep_extraction.md)

## Objective

Make the WebGPU EP an independently buildable and releasable component, first under an isolated staging root in the
ORT repository and then in the WebGPU EP repository.

The source transfer should be a controlled copy of an already independent staging root rather than a large refactor
performed at the same time as the transfer.

## Desired end state

The WebGPU EP repository owns:

- `OrtEpFactory` and `OrtEp` provider implementation.
- Kernels, contrib kernels, runtime, and device infrastructure.
- Support code copied from ORT.
- Dawn selection, patches, and build configuration.
- WGSL templates, generators, and generated-source policy.
- Provider-specific unit, integration, package, and regression tests, and browser tests of provider behavior.
- Shared and static provider build targets.
- Plugin packaging, CI, and release pipelines.
- Version metadata, compatibility policy, and release artifacts.
- User-facing provider documentation, which onnxruntime.ai references rather than duplicates.
- Issues and pull requests for the WebGPU EP.

ORT should consume versioned artifacts or source and should not remain an implementation or packaging repository for
the provider.

The deprecated JSEP TypeScript WebGPU compute path under `js/web/lib/wasm/jsep/` is out of scope. It is being removed
rather than moved. The WebNN code in that directory is unaffected by this work.

## Isolation strategy

Expand the existing `plugin-ep-webgpu/` directory, which already holds the plugin packaging, into the in-tree staging
root. Add provider source, build, dependency, and test ownership until the directory mirrors the intended external
repository. An example directory structure:

```text
plugin-ep-webgpu/
  cmake/
    patches/
      dawn/
  include/
  src/
    ep/
    kernels/
    runtime/
    support/
  tools/
    wgsl/
  test/
    unit/
    integration/
  python/
  csharp/
  VERSION_NUMBER
  MIN_ONNXRUNTIME_VERSION
```

Dawn keeps its current form: a pinned, fetched dependency with patches applied at build time. The staging root holds
the patches, and after code isolation also the pin, but not a vendored copy of the source.

All provider-owned build inputs should be reachable from that root without consulting an implicit list of files
elsewhere in the ORT tree.

During isolation:

- Move files into `plugin-ep-webgpu/` before code isolation, as one behavior-preserving change, so that later work
  lands at its final paths.
- Avoid changing behavior merely to change ownership.
- Keep ORT integration shims, the ORT code that adapts an ORT host or build to the provider, outside the staging
  root.
- Make generated files and downloaded dependencies explicit build outputs or inputs. WGSL generation remains a
  build-time step; the Python requirement it places on consuming builds is acceptable because ORT already requires
  Python.
- Add an ORT build option, the adjacent-checkout override, that takes the provider source from a WebGPU EP checkout
  outside the ORT tree. ORT uses it to build against provider changes before and after the source transfer.

## Private dependency removal

The provider uses ORT-internal code deliberately. While the implementation and the runtime live in one repository,
reusing ORT's kernel-authoring types and operator helpers avoids duplicating code that is already maintained next to
it. Moving the provider removes the condition that made that trade worthwhile: code it cannot reach from another
repository has to be replaced or copied before the staging root builds on its own. Unwinding the coupling is a
precondition of the source transfer.

The dividing line is the public ORT API. Everything else the provider depends on has to be addressed, whether it is
private implementation code or a utility ORT offers but does not ship. Those dependencies fall into three groups with
different dispositions:

- **Framework surface** — ORT's internal kernel-authoring types the provider is written against, such as `OpKernel`,
  `OpKernelInfo`, `KernelDef`, and `KernelRegistry`. In the plugin build, the EP API adapter under
  `include/onnxruntime/ep/adapter/` provides these types on top of the plugin EP API. Code isolation replaces them with
  equivalents owned by the WebGPU EP, which also removes the provider's dependence on the adapter. The adapter itself
  stays in ORT while other plugin EPs, such as the CUDA plugin EP, use it.
- **Operator helpers** — parameter parsing, shape math, and similar utilities shared with the CPU and CUDA EPs today
  only because everything lives in one repository. Copying these is the intended outcome, and the provider owns the
  correctness of its copies afterwards.
- **Plugin EP implementation utilities** — `include/onnxruntime/ep/api.h`, `common.h`, and
  `get_capability_utils.h`. ORT offers these for plugin EP implementations to use, and they depend only on the public
  C API, gsl, and the standard library. They are not shipped in the released package, so they are not public API and
  the provider copies them like anything else in this section.

Create a machine-reviewable inventory of:

- Private ORT headers included by provider sources.
- Private ORT libraries in provider link interfaces.
- Source files compiled into WebGPU EP targets from outside the staging root.
- Test-only dependencies on ORT internals.

Classify each dependency:

| Resolution | Use when |
| --- | --- |
| Existing public API | The plugin EP API already expresses the required runtime interaction |
| New public plugin API | The operation is a stable, generally useful runtime boundary |
| Provider-owned copy | The code is implementation support and can evolve independently |
| Provider-specific replacement | Existing ORT code is unsuitable as a cross-repository dependency |
| ORT integration shim | The behavior adapts an ORT host or build to the external provider but is not part of provider behavior |

Examples of ORT integration shims include registering a statically linked factory during ORT Web startup, translating
an ORT reduced-operator configuration into provider build input, selecting a pinned provider source archive, or
adapting JavaScript-owned browser objects to the public bridge. These remain in ORT because they describe how an ORT
host consumes the provider.

Copied code must preserve license and provenance. Once copied, it becomes code owned by the WebGPU EP and is not
synchronized with the ORT implementation.

## Standalone build contract

The staging root should build against the public ORT headers and an installed or pinned ORT package, without an
ORT source checkout.

Inventory the build variables and generated files ORT's build currently supplies to the provider, since each one is
either reproduced by the standalone build or becomes an input it must be given.

The standalone build should produce:

- A native shared plugin library.
- A static plugin library for `onnxruntime-web`.
- Test executables or packages that consume public ORT interfaces.
- Development artifacts from the same commit as release artifacts.

The build should support:

- Pinned and overridable ORT package and header locations.
- Pinned Dawn and other third-party dependencies.
- Reduced-operator input from an ORT Web build.
- Platform-specific symbol visibility and export rules.
- Reproducible source archives.
- Adjacent-checkout development from ORT.

Browser-hosted provider tests are an exception to the no-source-checkout rule, because static linkage requires
building ORT Web with the provider. WebGPU EP repository CI checks out a pinned ORT source revision and builds ORT Web
with the adjacent-checkout override pointing at the WebGPU EP checkout under test. That revision is selected by the
[cross-repository version policy](#cross-repository-version-policy). ORT separately validates its pinned WebGPU EP
revision as part of ORT Web release gating.

## Pipeline and packaging migration

All WebGPU plugin EP packaging moves with the provider, together with the CI and release pipelines that produce it. That
includes packages the
[Built-in EP consumer migration](../builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md)
workstream adds under `plugin-ep-webgpu/`. ORT keeps no WebGPU EP packaging inputs, other than what `onnxruntime-web`
needs to statically link the pinned WebGPU EP source.

Released packages must remain producible throughout. Until code isolation, plugin packages are built from the
in-tree `--use_webgpu shared_lib` build. Packaging switches to the standalone build when that build replaces the
in-tree one, with no period in which packages cannot be built.

WebGPU EP CI lanes in ORT do not share a single disposition:

- Lanes that build the built-in EP validate a configuration that stops existing, so they are retired.
- `onnxruntime-web` keeps static linkage against the pinned external source, so its WebAssembly build and browser-test
  lanes stay in ORT.
- Provider-owned validation, such as external-Dawn, WGSL shader-key, and plugin library builds, moves to the WebGPU EP
  repository.

WebGPU EP release branches use the `plugin-ep-webgpu/rel-*` prefix only because they share the ORT repository. After the
source transfer, the WebGPU EP repository uses ordinary release branches.

The packaging model is:

- Core ORT packages other than `onnxruntime-web` do not depend on or bundle the WebGPU EP.
- Users install the WebGPU plugin EP package separately.
- Plugin packages declare compatible ORT versions and fail clearly on incompatibility.
- Deprecated packages with the built-in WebGPU EP are retired instead of being converted into plugin-dependent packages.
- `onnxruntime-web` consumes an immutable source archive or commit for static linkage.

Which ORT packages stop including the built-in EP, and which plugin packages replace it, is owned by the
[Built-in EP consumer migration](../builtin_ep_consumer_migration/builtin_ep_consumer_migration_workstream.md)
workstream.

## Test relocation

This workstream owns the provider-specific tests: those that validate the WebGPU EP's implementation rather than
portable operator semantics. They include `onnxruntime/test/providers/webgpu`, `onnxruntime/test/webgpu`, and
provider-specific browser tests. Typical subjects are WGSL generation, Dawn integration, device features and limits,
caches, provider options, `GPUDevice` and `GPUBuffer` interop, device loss, and plugin package contents.

For these tests, this workstream:

- Inventories and classifies them, and keeps the inventory current as tests are added.
- Moves test sources and data into the staging root and then the WebGPU EP repository.
- Builds provider test targets against the plugin EP API and an installed ORT package rather than the ORT build
  graph.
- Provides CI environments, devices, and browser hosts for the relocated lanes.
- Retains in-tree originals until their relocated equivalents run.
- Defines the extraction gate: every provider-specific test is classified, and has moved or has blocking equivalent
  coverage.

The `test-conformance` workstream owns the generic operator tests, which move to the portable EP op conformance suite,
and the coverage continuity rules that apply to every moved or replaced test. See
[Test ownership and operator conformance](../test_ownership_and_conformance/test_ownership_and_conformance_workstream.md).

## Repository foundation

The WebGPU EP repository skeleton can be created before isolation is complete to validate:

- Directory and CMake layout.
- Required checks and platform matrix.
- Dependency caching and Dawn build time.
- Version and compatibility metadata.
- Artifact naming and retention.
- Issue ownership and contribution policy.
- Release automation.
- Component governance registration for Dawn and other dependencies, currently under `cgmanifests/webgpu/`.
- Security review, signing, and compliant release pipelines.

The compliance items are long-lead in practice and are easy to defer until they block a release. Establishing them
with the skeleton keeps them off the critical path.

## History migration

Create a history-migration manifest that lists every current and historical path whose changes should be retained.
The implementation has moved across multiple ORT directories, and path filtering does not automatically follow every
rename. Filtering only the final `plugin-ep-webgpu/` directory would therefore omit earlier provider history. The
current WebGPU EP path list in `plugin-ep-webgpu/paths.txt`, used for release notes, is a starting point.

Use `git filter-repo` or equivalent tooling to:

- Select the complete historical path set.
- Remap those paths into the WebGPU EP repository layout.
- Retain relevant authors, dates, commit messages, branches, tags, and merge relationships where practical.
- Exclude unrelated ORT source and history.

The filtered import rewrites commit IDs. Pull requests, reviews, issues, and other GitHub metadata are not Git objects
and do not transfer with repository history. Record the source ORT repository, extraction commit, filtering command or
script, and path manifest in the WebGPU EP repository so commits can be traced back to their original context.

After the source transfer, issues and pull requests for the provider belong in the WebGPU EP repository. Items open in
`microsoft/onnxruntime` at transfer time need a disposition. Items that concern the provider are migrated to the
WebGPU EP repository. Items that concern ORT-side integration stay where they are.

Perform and review a trial history import before the source transfer. Verify representative files with `git log`
and blame, and confirm that the resulting repository does not contain unrelated or sensitive content.

## Versioning and provenance

The WebGPU EP version is independent from the ORT version. Compatibility metadata declares the minimum and tested ORT
versions instead of coupling release numbers.

Package signing, provenance, and release controls should meet the same requirements as comparable ORT core packages.

ORT should consume WebGPU EP source using the standard mechanism used for comparable third-party source dependencies.
Staging-root design chooses that mechanism from the ones ORT already uses.

## Cross-repository version policy

Each repository pins the other, so the pins must be arranged so that the dependency does not become circular. Only
one lane, the integration lane, builds against an unreleased ORT, and it never blocks a merge:

| Lane | Built or run against | Blocking |
| --- | --- | --- |
| WebGPU EP build | A released ORT version providing every EP API feature the provider references | Yes |
| WebGPU EP minimum-version validation | The declared `MIN_ONNXRUNTIME_VERSION` runtime | Yes |
| WebGPU EP browser tests | ORT Web built from the same released ORT revision as the build lane, consumed as source rather than as a package | Yes |
| WebGPU EP integration | ORT main | No |
| ORT | Its pinned WebGPU EP revision | Yes |

The blocking WebGPU EP lanes all target immutable released ORT artifacts — a package for the build and minimum-version
lanes, a source revision for browser tests — so none of them can wait on an ORT revision that does not yet exist. ORT
advances its WebGPU EP pin on its own schedule and declines the update when it fails.

Two ORT versions matter here, and they are not the same number:

- The **build-against version** must declare every EP API the provider references, including calls reached only
  through a runtime version gate, because a gated call still needs its declaration to compile.
- The **runtime floor**, `MIN_ONNXRUNTIME_VERSION`, is the oldest runtime the provider loads against. It can be
  lower, because newer calls are gated on the ORT API version detected at runtime.

They coincide only while nothing is gated above the floor. A build against newer headers cannot detect a mis-gated
call, so the floor has to be exercised by running against it. That is what the minimum-version validation lane does.

The non-blocking integration lane against ORT main exists to catch ORT changes that break the provider while the fix
is still cheap. None of the blocking WebGPU EP lanes can do this: they all target released ORT versions, so a regression
introduced on main stays invisible until it ships.

A failure in the integration lane is an ORT compatibility regression and is fixed in ORT, because the boundary is the
public plugin EP API. The exception is a provider dependency on unspecified behavior, which is fixed in the WebGPU EP
repository. Without a stated owner the lane goes permanently red and stops being read.

Adopting a newly added EP API therefore requires an ORT release carrying it before the provider can build against it.
This does not force the runtime floor upward, since the new call can be gated. The wait is a scheduling cost rather
than a deadlock: both repositories keep landing changes while it elapses. Building against an ORT pre-release could
shorten it; whether to allow that is an open question.

## Work packages

1. **Dependency inventory:** enumerate includes, libraries, generated inputs, and build assumptions.
2. **Staging-root design:** define layout, targets, ORT package inputs, and integration shims.
3. **Staging-root move:** relocate provider sources, Dawn patches, the WGSL templates and generator, and remaining
   plugin packaging inputs into the staging root without changing behavior.
4. **Built-in EP removal:** once no package uses the built-in EP, remove its build configuration, internal
   registration, and CI lanes, with the plugin lanes carrying the WebGPU EP test coverage those lanes provided.
5. **Code isolation and standalone build:** replace the framework surface with equivalents owned by the WebGPU EP, copy
   or replace the remaining implementation helpers, take over the Dawn dependency pin and fetch, produce static and
   shared artifacts outside the ORT build graph, and switch plugin packaging onto that build.
6. **Minimum-version validation:** run the provider against its declared `MIN_ONNXRUNTIME_VERSION` runtime so the
   floor is verified rather than claimed.
7. **Repository and CI scaffold:** validate clean-checkout development and release jobs, including component
   governance and compliance registration for the WebGPU EP repository.
8. **Provider-specific tests:** inventory and classify the provider-specific tests, relocate them with the provider
   sources, and make the relocated lanes blocking before removing the in-tree originals (see
   [Test relocation](#test-relocation)).
9. **Source transfer:** copy the proven staging root, import filtered history, and switch ORT to pinned consumption.

The staging-root move is deliberately separate and mechanical. It is one behavior-preserving relocation that
conflicts with in-flight WebGPU EP changes exactly once, and it lets later contributions land in the destination rather
than adding to the isolation work.

Code isolation and the standalone build are one package because the provider is not independently buildable until the
framework surface is replaced, and that replacement is most of the work. Plugin packaging switches to the standalone
build in the same package so that packages can be produced throughout. Until the separate build exists, isolation
progress is visible in the WebGPU EP target's include and link lists in `cmake/onnxruntime_providers_webgpu.cmake`;
those lists are expected to shrink monotonically.

Sequencing:

- Dependency inventory, staging-root design, repository and CI scaffold, and the provider-specific test inventory can
  start immediately and proceed in parallel.
- The staging-root move depends on staging-root design. It is short and can start as soon as the layout is defined,
  so it is not expected to determine the end date.
- Relocating files does not change which base classes the provider uses, so the existing built-in EP build keeps
  working from the new location.
- Built-in EP removal depends on every consumer having moved off the built-in EP: `onnxruntime-web` through static
  plugin registration in the `plugin-boundary` workstream, and the other consumers through the
  `builtin-ep-consumer-migration` workstream. It also depends on blocking plugin lanes covering the behavior and
  platforms of each built-in EP CI lane it retires, unless a lane is deliberately dropped. That coverage need not wait
  for the `test-conformance` WebGPU parity gate.
- Code isolation and standalone build depends on the dependency inventory, the staging-root move, and built-in EP
  removal, since the framework surface it replaces is what the built-in EP is built on.
- Minimum-version validation already runs in the plugin packaging pipelines, which smoke-test the packages against the
  floor runtime. It moves with plugin packaging onto the standalone build.
- Source transfer is the final package and depends on all of the others.

## Interfaces with other workstreams

### Plugin boundary and Web/Wasm integration

- Private-dependency findings may create plugin API work.
- `provider-isolation` consumes public plugin EP API headers and static registration contracts.
- Ownership of the `onnxruntime-web` browser bridge code must be agreed before that code moves.

### Test ownership and operator conformance

- `provider-isolation` owns the inventory, classification, relocation, and extraction gate for provider-specific
  tests.
- The `test-conformance` workstream owns the generic operator tests and the coverage continuity rules.
- `provider-isolation` supplies WebGPU EP repository test targets, CI environments, and browser hosts.

### Built-in EP consumer migration

- The `builtin-ep-consumer-migration` workstream adds the plugin packages its consumers need, built from the existing
  plugin EP build, and moves those consumers off the built-in EP. Its packages live under `plugin-ep-webgpu/` and go
  to the WebGPU EP repository with the rest of the staging root.
- Built-in EP removal waits for that workstream.

## Completion criteria

### Isolation milestone

The staging root is ready for transfer when a clean copy of it builds the artifacts listed in
[Standalone build contract](#standalone-build-contract), runs the provider-specific tests, and produces the plugin
packages, with every build input either inside the root or a declared external dependency, and no private ORT headers
or libraries in the link interface. The ORT package and the pinned third-party dependencies are declared external
inputs, not exceptions to the milestone.

### End state

The provider lives in the WebGPU EP repository:

- The WebGPU EP repository CI builds, tests, and packages a clean checkout.
- ORT can consume a pinned WebGPU EP source artifact and can override it with an adjacent checkout.
- ORT retains provider integration shims only, not provider implementation, build, or packaging inputs.
- Native ORT packages remain independent of the WebGPU EP.

## Open questions

- Which copied ORT helpers need independent namespaces or API cleanup before transfer?
- How should reduced-operator configuration be represented as an external provider input?
- Which platforms and architectures are required for the first independent release?
- Which ORT-standard dependency mechanism should consume the WebGPU EP source for WebAssembly builds?
- What compatibility window should the WebGPU EP promise across ORT releases?
- May the WebGPU EP's build-against ORT version reference a pre-release, to shorten the wait for a newly added EP API?
