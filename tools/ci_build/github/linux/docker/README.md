# Refreshing ORT build images

The manylinux CPU and CUDA images extend separately maintained upstream base
images. Changing this directory does not rebuild or publish those upstream bases.

`tools/ci_build/get_docker_image.py` always requests a fresh base-image resolution,
including when it uses a registry-backed buildx layer cache. Ordinary builds
continue to reuse cached layers. For an authorized security refresh, include
`--no-cache` in `--docker-build-args` to rerun package installation even when the
base digest has not changed. The `DockerBuildArgs` pipeline-template parameter
forwards this option to the helper.

The manylinux CPU, CUDA and WebGPU images inherit Node/npm from their producer
bases instead of reinstalling them. Custom `BASEIMAGE` overrides must also provide
Node/npm.

Build and promote upstream test images before changing `BASEIMAGE` defaults or
pipeline/workflow overrides for validation. Use verified immutable digests, preserve the
consuming image's OS/manylinux ABI and CUDA compatibility, and keep exported
CUDA-plugin metadata consistent. Rebuild and scan the derived image too; moving
a registry tag does not replace a running container. Promotion is not release
approval: complete the validation and scan gates before merging consumer changes.

## Central base-image configuration

[`base-images.json`](base-images.json) is the source of truth for the shared
ACR `repository_path`, immutable digests, promotion tags and known producer build IDs.
Each key in `images` is the image name as well as its family identifier; there is
no duplicate per-entry image name or full registry URL.
Its `dockerfile_defaults` map selects a family for each managed Dockerfile.
For routine base refreshes, update only the affected `images` entries in this
manifest. Tags are provenance metadata; builds always use `repository@digest`.

ADO passes `BaseImageFamily` through `get-docker-image-steps.yml` to
`get_docker_image.py --base-image-family`. GitHub uses the local
`.github/actions/build-docker-image` action, optionally selecting a
`base-image-family` (or `base_image_family` in `reusable_linux_build.yml`).
Both call `resolve_docker_base_image.py`, using the Dockerfile's configured
default when no family or explicit `BASEIMAGE` argument is supplied.
Unknown families and conflicting family/explicit-image selections fail.
ADO and local helper calls continue to resolve ACR references. The GitHub wrapper
uses `--registry ghcr`. Each entry's boolean `is_staging` selects either
`ghcr.io/microsoft/onnxruntime/base/<family>` (`false`, also the default when
omitted) or `ghcr.io/microsoft/onnxruntime/base/staging-<family>` (`true`).
Strings such as `"false"` and numeric values are rejected, not coerced.
The source is always `onnxruntimebuildcache.azurecr.io/<repository_path>/<family>`;
the shared path is restricted to `internal/azureml/onnxruntime/build`.
Registry hosts and the GHCR namespace are fixed in code. The `staging-` prefix
is reserved for GHCR destinations, not inventory family keys. Both registries
use the same inventory digest; no second digest inventory is maintained.

The resolver CLI writes a single line to stdout: with `--family` alone, an
immutable `repository@sha256:digest` reference; with `--dockerfile`, shell-quoted
Docker build arguments, retaining supplied arguments and adding the configured
`BASEIMAGE` if needed. The GitHub wrapper captures that line and appends
`build-args=<resolved arguments>` to `$GITHUB_OUTPUT`, exposing
`steps.resolve.outputs.build-args` to the next step. Resolution failures exit
before any step output is written.

The GitHub wrapper resolves the digest before invoking the existing Docker
action, so the digest enters its build-argument cache key. A manifest update
therefore invalidates the appropriate derived-image cache without changing the
existing registry publishing policy. CUDA plugin metadata also records the
resolved immutable reference so downstream tests use the packaging run's base,
not the current manifest's selection.

Managed Dockerfiles intentionally declare `ARG BASEIMAGE` without a pinned
default. From the repository root, use the helper for local builds:

```shell
python tools/ci_build/get_docker_image.py \
  --dockerfile tools/ci_build/github/linux/docker/Dockerfile.manylinux2_28_cuda \
  --context tools/ci_build/github/linux/docker \
  --repository ort-cuda-local \
  --base-image-family cuda13_x64_almalinux8_gcc14 \
  --docker-build-args="--build-arg TRT_VERSION="
```

Omit `--base-image-family` to use the manifest's Dockerfile default.
Without `--container-registry`, this helper does not push an image.
For a raw `docker build`, explicitly supply `--build-arg BASEIMAGE=<reference>`;
Docker itself cannot read the manifest. Explicit image arguments remain
supported for custom images and historical packaging metadata.

## Promoting approved bases from ACR to GHCR

ADO remains the trusted producer and stages images in ACR. The
[`Promote approved base images`](../../../../../.github/workflows/promote_base_images.yml)
workflow copies inventory-approved images without rebuilding them. Its manual path accepts
one `family` from `base-images.json`, or `all`, and a `channel` of `staging`
(the default) or `production`. It does not accept registry
locations, tags, digests, scripts or checkout refs as inputs.

The mapping is:

| Purpose | Reference |
| --- | --- |
| Source | `onnxruntimebuildcache.azurecr.io/<repository_path>/<family>@<inventory digest>` |
| Promoted version | `ghcr.io/microsoft/onnxruntime/base/<family>:<inventory tag>` |
| GitHub build input | Production or staging repository selected by `is_staging`, pinned with `@<inventory digest>` |
| Staging version | `ghcr.io/microsoft/onnxruntime/base/staging-<family>:<inventory tag>` |
| Staging build input | `ghcr.io/microsoft/onnxruntime/base/staging-<family>@<inventory digest>` |

Skopeo copies directly between registries, without a Docker daemon.
[`skopeo copy --all --preserve-digests`](https://github.com/containers/skopeo/blob/v1.15.0/docs/skopeo-copy.1.md)
copies all platforms, the original manifest/index and its referenced layers,
and fails if digests cannot be preserved. A single-platform Docker
pull/tag/push is not equivalent. The helper hashes the raw source manifest
against the inventory pin, rejects conflicting destination version tags or
incompatible existing pinned content, then verifies both the destination tag
and digest against the exact source bytes. Reruns request the same full-platform
copy rather than skipping it based on the root digest. No manifest conversion is requested.
This does not copy unrelated OCI referrers or establish new scan/signing approval.

The workflow only runs by manual dispatch in `microsoft/onnxruntime` on protected
`base-image-staging`. Pushes and dispatches on `main` cannot publish.
The explicit `channel` input selects `staging-<family>` or the production `<family>`
repository, independently of the JSON's `is_staging` consumer selection. Both
channels use the `base-image-promotion` environment and its configured approvers,
configuration variables and Azure OIDC trust. Each run uses
the triggering commit's reviewed code and inventory. The Python helper checks the same repository,
event, protected ref and workflow path before credentials are accessed. There is no
`pull_request_target`, fork checkout or automatic publishing from a consumer job.
Workflow concurrency serializes promotions across all families. Registry
tag checks are not an atomic compare-and-swap against independent publishers:
owners must reserve this destination namespace for this workflow and prevent
other writers from racing it. Promotion of `all` is not transactional; an error
stops further copies but does not roll back already verified images.

### Testing candidate base images

Use the protected upstream `base-image-staging` branch to review candidate
`base-images.json` pins and producer metadata without changing the inventory on
`main`. Once this workflow exists on the default branch, an authorized maintainer
can manually publish a selected family (or `all`) from the reviewed staging-branch
inventory, first using `channel=staging`:

```shell
gh workflow run promote_base_images.yml --repo microsoft/onnxruntime \
  --ref base-image-staging -f family=cpu_x64_almalinux8_gcc14 -f channel=staging
```

After a trusted staging run publishes a candidate, a developer tests it by changing
only that family's JSON entry on their own development branch, pushing that branch
and opening a **draft PR against `main`**. No PR targeting `base-image-staging` is
required for this flow. For example, change these fields under
`images.cpu_x64_almalinux8_gcc14`:

```json
{
  "is_staging": true,
  "digest": "sha256:<candidate digest>"
}
```

Keep the shared `repository_path` and family key, and record the correct tag,
producer build and producer source commit for the candidate. `is_staging` changes
only the GHCR image name, not the ACR source or the image digest. Existing Docker
consumers automatically use that checkout's selected GHCR repository and digest
on developer branches and ordinary fork PRs, without workflow changes or channel
inputs. The digest is the image's content digest, not a Git commit or a tag.
Changing only `tag` does not change the image tested.

The test inventory must match the candidate digests already promoted by a trusted
upstream staging run. PR jobs only consume images and cannot publish bases.
New, unpromoted staging pins fail with staging-specific promotion instructions.
The draft PR's `main` target matches the ordinary CI branch filters, while its
JSON selects staging images. Consumer workflows retain their existing trigger
filters; they do not need to accept PRs targeting the staging branch.

Explicit staging `BASEIMAGE` references are checked against the checkout's selected
repository and digest too; an unselected production/staging repository is rejected.
ADO/local defaults remain ACR and ignore the GHCR selection when choosing their base.

After validation, submit the tested pins and producer metadata for review into
`main`, but **publish production before merging**. Manually run the same workflow
on `base-image-staging` with `channel=production`:

```shell
gh workflow run promote_base_images.yml --repo microsoft/onnxruntime \
  --ref base-image-staging -f family=cpu_x64_almalinux8_gcc14 -f channel=production
```

Confirm that the reviewed inventory at the triggering commit contains exactly
the tested digest and producer metadata; the staging branch may have advanced
since testing. Production copies that immutable ACR digest into `<family>`, not
a mutable staging tag. Wait for successful production verification and confirm
anonymous access, then change the developer PR's `is_staging` to `false` without
changing the tested digest. Run CI against the production references before
merging. There is no post-merge promotion step: `main` changes only after every
required production image already exists.

This makes the consumer inventory cutover atomic with the PR merge, not a
transaction spanning Git and the registry. A failed or partial promotion leaves
`main` on its previous pins; do not merge until all required copies succeed.

Staging requires the protected staging branch to be allowed by the shared
promotion environment, plus approved package access and visibility. The branch,
environment settings and staging package visibility are not changed by this
code. Separate package names isolate image references, not token authority:
GitHub's repository `GITHUB_TOKEN` is not namespace-scoped. Staging code must be
trusted and reviewed because it can publish both channels. Staging images also
require redistribution approval and verified anonymous access before fork tests.

### Consumer integration testing

Once approved images have been promoted and an owner has verified public visibility
and anonymous pulls, existing CI workflows can test consumer changes on a test branch.
Both promotion channels require a manual dispatch from the protected upstream
staging branch; consumer branches cannot publish.

For fork validation, push the JSON changes to a development branch in a fork and
open a draft pull request against upstream `main`, without merging it. The PR's
JSON selects production or staging bases. Existing
`pull_request` CI then tests the proposed GHCR consumer changes from the PR merge
ref. Confirm the GHCR preflight and Docker build/pull work without ACR login.
The promotion workflow must not run in that PR or gain publisher credentials.
This tests base-image distribution, not separate Windows SDK Blob authorization.

Rerun the same approved promotion run from Actions to test idempotence; an
authorized maintainer can also use `gh run rerun <promotion-run-id> --repo microsoft/onnxruntime`.
Do not delete packages or invent a new pin to exercise missing-image/collision
handling; use the offline mocks for those negative cases.

New GHCR packages may be **private**, even for a public repository. Following
redistribution approval, a package owner must explicitly make each package public
and verify anonymous access to the pinned digest. The workflow never changes
visibility, Azure RBAC/federation, GitHub variables/settings or runner identities.
A successful authenticated promotion does **not** prove anonymous pull availability.

Registry credentials are written only to a private, temporary Skopeo auth file;
the GitHub token is removed from the child-process environment and credentials
are not passed on command lines or printed. The auth file is removed on success
and exceptions. Azure CLI uses an isolated cache under the hosted runner's
temporary directory, removed by an `always()` step, also covering interrupted
copy cleanup. Hard termination still relies on disposal of the hosted runner.
Command failures report the failed tool/subcommand and exit code; raw tool
output is withheld to avoid exposing credential-bearing diagnostics.

### GitHub consumer failures

Managed GitHub consumers default to GHCR. Before invoking the Docker build/cache
action, the wrapper anonymously requests the inventory-pinned manifest and
verifies its digest. It does not use publisher credentials. The wrapper does not
accept or pass an ACR registry name to the downstream action, so it never requests
the downstream action's managed-identity ACR login. Explicit custom/historical
ACR overrides require separately provisioned authentication; this build action
does not provide it.

A structured registry `404` with `MANIFEST_UNKNOWN` or `NAME_UNKNOWN` produces
an error identifying the missing digest, the promotion workflow, the selected
family and the command an authorized maintainer must run before retrying CI.
There is no ACR fallback and no automatic workflow dispatch. Authentication or
visibility denials (`401`/`403`), rate limits (`429`), network/TLS errors and
unrecognized `404`s fail separately: they do not prove an image is absent and
do not recommend publication. GHCR can deny anonymous token acquisition for a
private or nonexistent package, so such a denial cannot safely be classified
as a missing image.

Until owners finish promotion **and** public visibility verification, this
default-GHCR rollout can block GitHub builds. Existing ADO/local ACR behavior
and separate Windows SDK Blob access are unchanged. Offline unit/mock tests
cover selection, digest checks, copy flags, collisions, errors, cleanup and
trust guards; they do not establish production promotion or public-pull success.

## Current official base images

The manifest records the nine consumed official AlmaLinux8 and AlmaLinux9 families alongside
their tags, digests and producer build IDs. Its `producer_builds` entries record
the source commits for those builds. ADO and GitHub consumers
select these families rather than duplicating their pins or current release
provenance in this document or CI files.

CUDA13 ARM64 selections use the refreshed AlmaLinux9 family from the same
official producer build as the AlmaLinux8 families. Its repository now uses the
shared promotion namespace rather than the historical image's namespace.
The AlmaLinux8 ARM64 CUDA family is not an ABI-compatible replacement.
The new bases provide CPython 3.11--3.14, not 3.10, so CUDA, TensorRT and WebGPU
CI jobs that previously selected `/opt/python/cp310-cp310` now select
`/opt/python/cp311-cp311` consistently for build and test.

The dependency refresh alone is not a clean-scan claim. npm 11.21.1 still bundles
`ip-address` 10.7.2, below the report's 10.7.4 target. CUDA's Nsight `nic_sampler`
also needs a patched NVIDIA payload, not a newer host Go compiler. Keep profiling
enabled and retain that vendor fix as an outstanding remediation gate.
