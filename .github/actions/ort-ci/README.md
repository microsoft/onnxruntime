# ORT CI actions

These Node.js 24 actions are maintained in this repository. Workflows run the
committed bundles directly; they do not install npm packages or fetch the action
implementation from another repository at runtime. Check out this repository before invoking a local action.
The existing Docker base-image and build-tool composite actions remain the public
interfaces for those operations.

## Provenance

Imported from the MIT-licensed `microsoft/onnxruntime-github-actions` repository
at the versions previously pinned by ORT:

| Action | Release | Artifact commit | Source commit |
| --- | --- | --- | --- |
| build-docker-image | v0.0.12 | 8bad63a3c05d448311dfa8e5f531171c97471aa1 | 5d966319031345280ef62a9ec43ac3d8947aa803 |
| build-minimal-ort-and-run-tests | v0.0.14 | efa14f1fd8b27f52a47d9f0cacdbf642972c6090 | cb0d2038e3c76527e84d100fd762a1b8d569a62b |
| run-build-script-in-docker | v0.0.14 | efa14f1fd8b27f52a47d9f0cacdbf642972c6090 | cb0d2038e3c76527e84d100fd762a1b8d569a62b |
| setup-build-tools | v0.0.15 | f752b887c8e6e687f7fc0bca48918da42d1146a8 | 8a3554011fa79c6fede054cc4b519ef77e2b2076 |

Action entry points and metadata were copied from these source revisions. The
shared helper and existing unit tests come from v0.0.15. Its only helper change
since v0.0.12/v0.0.14 is the Windows ARM64 identifier in `getArchIdentifier`,
which is used only by setup-build-tools. The releases have identical npm locks;
the local lock retains their runtime dependency resolutions, removing unused
development tooling. The upstream MIT license is included in `LICENSE`.

Only the four actions ORT uses are included. Bundles are rebuilt locally rather
than copied from release artifacts; source maps are omitted to avoid committing
duplicate source/dependency trees. Runtime dependency updates and hash-algorithm
hardening are intentionally separate from this migration.

## Development

With Node.js 24, from this directory:

```sh
npm ci
npm test
npm run build
npm run check-dist
```

Commit source, metadata, lockfile, and all four `dist/index.js` files together.
`build.mjs` fixes the action list, target, minification, working directory and
esbuild version (via the lockfile). `check-dist` rebuilds in memory and compares
every bundle byte-for-byte, failing for missing or stale output. The
`Local CI actions` job in the lint workflow runs this check and the unit tests on
Linux; `.gitattributes` preserves reproducibility on Windows checkouts too.

The Docker action's Azure registry input, Azure CLI authentication and ACR logout
have been removed. Only optional GHCR authentication via `GITHUB_TOKEN` remains;
there is no OIDC or managed-identity login. Registry access otherwise relies on
public images or pre-existing Docker credentials. Docker cache/push policy, build
flags, tool downloads and test-summary behavior are retained.

This migration covers GitHub Actions only. The Azure Pipelines helper
`tools/ci_build/run_setup_build_tools_gh_action.py` and its v0.0.9 archive download
are intentionally unchanged and still depend on the original repository.

The vendored dependencies have known advisories inherited from the pinned
releases; this migration is not a dependency-security update.
