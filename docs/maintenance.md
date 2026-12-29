# Build, check, upgrade and roll back

[Component matrix](components.md) · [Build from a partial source tree](python-builds.md) · [Runtime acceptance](validation.md) · [Security](../SECURITY.md)

## Independent changes

The [admitted model list](../pyproject.toml) drives integration. A provider owns its loaders, operator selection, precision, graph, batching, streaming, fallback and numerical tests. The common layer supplies discovery, contracts and execution identity. Promote a shared implementation only with an owner, a versioned descriptor, explicit consumers and independent parity tests. Keep model-only experiments out of unrelated model dependency closures.

Record a short handoff in Git for each update. Include the source revision, reviewed changed paths, imported revision, component versions, required libraries, interface changes, checks with input IDs, unsupported features, excluded changes with reasons and the next sync point. Use an integration branch and review each delta against the last imported revision. No live coordination between model teams is required. Keep internal branch names, machine identifiers, secrets and raw test materials out of the public source archive.

### Change a component

1. Update the provider or shared library descriptor and its inventory. Use the [source refresh procedure](rebuild.md#6-refresh-a-changed-source). Keep the release selection explicit. Never repair an integrity error by skipping verification.
2. Bump the affected distribution for every changed payload or metadata field. A core change requires new versions for all providers whose exact dependency changes. Bump a library and the providers that pin it together. Keep unrelated distributions byte-identical or give them a new version.
3. Confirm the existing public tag, filenames and hashes. [dev1 public assets](../deployment/releases/v0.1.0.dev1.json) and the [rebuilt dev1 SDK inventory](../deployment/releases/v0.1.0.dev1.matrix.json) serve different purposes. The latter includes locally reconstructed files that may never have been uploaded.
4. Run the [read-only workflow](../.github/workflows/sdk.yml). Main, integration, candidate, release, tag and pull request runs check the complete matrix. The manual target accepts `core`, one shared library or one model. Scoped jobs test the selected dependency closure. A failed or unfinished unrelated model does not veto its standalone release. A bundle must pass as a whole.

## Build a candidate

Use clean CPython 3.11 and 3.12 virtual environments. From the same source root, once per version, choose a new external directory. This is an artifact build only.

```bash
set -eu
export ROOT="$PWD" OUT="$(mktemp -d)"
export PREVIOUS="$ROOT/deployment/releases/v0.1.0.dev1.matrix.json"
python3.12 -m venv "$OUT/builder"
export BUILD="$OUT/builder/bin/python"
"$BUILD" -Im pip install build==1.2.2.post1 hatchling==1.27.0 packaging==24.2
"$BUILD" -IB tools/check_sdk_builds.py --all-combinations --previous "$PREVIOUS" --output "$OUT/builds"
"$BUILD" -IBS tools/release_sdk.py --builds "$OUT/builds" --previous "$PREVIOUS" --output "$OUT/sdk"
"$BUILD" -IBS tools/release_sdk.py --previous "$PREVIOUS" --verify "$OUT/sdk"
"$BUILD" -IBS tools/get_release.py --tag v0.1.0.dev1 whisper cosyvoice2 parakeet nemotron canary --directory "$OUT/prior"
"$BUILD" -IB tools/check_sdk_lifecycle.py "$OUT/sdk" --previous "$OUT/prior"
(cd "$OUT/sdk" && sha256sum --strict --check --quiet SHA256SUMS)
sha256sum "$OUT/sdk/SHA256SUMS"
```

Use `--matrix` in place of `--all-combinations` for routine coverage. For a scoped model, use `--models canary --matrix` on the build command and `--models canary` on both release commands and the lifecycle check. Fetch only its previous file. If the model has no previous release, omit the lifecycle `--previous` directory. Use `--component core` or a library name instead of model selection for code-only releases. The integrated matrix tests every nonempty admitted subset and the split components. The final SDK staging directory includes only the selected, documented products.

### Release checklist

- Run [offline source and loopback tests](rebuild.md#1-check-the-shared-source). Run selected installed numerical suites in their target environments and recheck the Whisper reference on supported CPU dispatch paths. Reject extra stdout before or after a JSON document.
- Compare both builder outputs with `diff -qr`, verify all checksums and use `twine check --strict` on **every** wheel and sdist. Check the wheel contents, Python requirements, names, licenses, file ownership, integrity manifests, exact dependency edges and unauthorized neighboring files. Preserve the previous ledger and refuse any changed bytes under an existing filename.
- Run lifecycle tests, exercise conflicting profiles and verify the actual target [inference stack](../tools/inference_stack.py). For an installed suite add `--family canary --wheelhouse "$CACHE/deps" --suites` to the lifecycle command with verified CPU dependencies.
- Verify each proposed device variant on an allocated card with matching identities. Keep short workload screens separate from capacity and external comparisons. Document any incomplete target and block its claims. Retain a complete previous working deployment.
- Build [the offline site](site/README.md) and check links, sample terms, release notes, notice files, hashes, source inclusion and rollback commands. Never bundle site caches, model weights, operator caches, private evidence or recordings in an SDK archive.
- Review the release scope, version, hashes and limitations with the maintainer. CI never publishes, tags or deploys. A public release, package index or image registry upload needs its own approval. Keep old tags immutable and record the resulting public artifact digests separately.

## Rollback

Stage an upgrade beside the running version. Keep the old venv or digest-pinned image, matching toolkit, locks, credentials reference, configuration, model registry and health check available. Verify the candidate, start a new worker on its assigned resources, drain the old worker and redirect only new requests. Keep in-flight streams on their original worker.

On an integrity, behavior, readiness or latency failure, stop admission to the candidate, drain or cancel per service policy, restore the previous routing target and verify its `doctor` output and a real request. Confirm no stale worker owns a device before removing any temporary files. When using a single card, drain and release before starting the replacement. With incompatible registries keep versioned copies and avoid in-place rewrites.

For a fresh reconstruction of the public baseline, use [the current download path](start.md#start-from-the-public-release) with a new `WORK`. For a previous split release use **that release's** verified ledger, constraints and dependency locks, never a partial downgrade of an exact-pinned dependency. Preserve failed evidence in restricted storage. Issue a new revision for corrections without rewriting published history.
