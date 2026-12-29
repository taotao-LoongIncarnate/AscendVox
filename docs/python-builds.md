# Select the Python models to ship

[Install prebuilt components](components.md) · [Stage a distribution](maintenance.md#build-a-candidate) · [Target-specific dependency locks](installation.md)

[简体中文](python-builds.zh-CN.md)

Choose the method that fits your update process. Both expose `import ascendvox`,
`python -m ascendvox` and the `ascendvox` command.

| Need | Build setting | Files installed |
| --- | --- | --- |
| A self-contained recognition SDK | `-Cmodels=whisper` | Core and Whisper |
| A self-contained synthesis SDK | `-Cmodels=cosyvoice2` | Core and CosyVoice 2 |
| Native streaming recognition | `-Cmodels=nemotron` | Core, FastConformer, transducer and Nemotron |
| Recognition and speech translation | `-Cmodels=canary` | Core, FastConformer and Canary |
| One wheel for a mix of tasks | `-Cmodels=whisper,cosyvoice2,parakeet` | One copy of the core, selected providers and their libraries |
| SDK and CLI only | `-Ccomponent=core` | Core with an empty registry |
| Upgrade recognition separately | `-Ccomponent=whisper` | `ascendvox-whisper` with a dependency on the core |
| Upgrade synthesis separately | `-Ccomponent=cosyvoice2` | `ascendvox-cosyvoice2` with a dependency on the core |
| Upgrade Parakeet separately | `-Ccomponent=parakeet` | `ascendvox-parakeet` with exact core, FastConformer and transducer requirements |
| Build a shared library alone | `-Ccomponent=fastconformer` or `-Ccomponent=transducer` | A versioned implementation library with no CLI or provider registration |

The repository's default set is explicitly listed in [pyproject.toml](../pyproject.toml).
Omitting a setting builds Whisper and CosyVoice 2. A new model directory cannot change the
default. A build fails if **any requested** provider is missing or damaged.
To ship just the ready models, select them explicitly. A missing or broken
unselected model, inventory or builder does not block the chosen build.

## Build a bundle

Work on Linux with Python 3.11 or 3.12. Run in a verified checkout. Keep
the output outside it. For completely offline operation, provision the
following build packages and their dependencies from your trusted wheelhouse
first. The build and verification steps need no model dependencies or weights.

```bash
export OUT="$(mktemp -d)"
python3.12 -m venv "$OUT/builder"
export PY="$OUT/builder/bin/python"
"$PY" -m pip install build==1.2.2.post1 hatchling==1.27.0
export MODELS=whisper
"$PY" -B -m build --no-isolation -Cmodels="$MODELS" -o "$OUT/dist" .
python -B -S tools/check_dist.py --models "$MODELS" "$OUT/dist"
```

For synthesis set `MODELS=cosyvoice2`. To combine all five set
`MODELS=whisper,cosyvoice2,parakeet,nemotron,canary`. Use a fresh directory per selection.
The local version of a bundle includes its model and library names and
versions in stable order. A label longer than 96 characters becomes
`bundle.h` followed by the SHA-256 of the canonical name-to-version map.
This keeps archive names short. Use `ascendvox doctor --files` to read the
versions. These wheels are for direct installation and
controlled distribution. Public package indexes can reject local versions.
Use the component format for independently versioned index packages.

A build creates an sdist with static Python metadata, its selected
inventories, a filtered file map, the build backend and the verifier.
Building from this sdist chooses the same models without extra flags.
A different selection is rejected. Extract only a trusted archive.
From its root, run `python -B -S tools/check_dist.py "$OUT/dist"` against
the original wheel and sdist. Keep the trusted archive hashes separately.
To list the exact checkout inputs ahead of time, run the following at the
origin of your source snapshot.

```bash
python -B -S tools/check_dist.py --inputs --models "$MODELS" > "$OUT/paths"
```

Copy just those relative paths from the same revision to build elsewhere.
The native runtime builders and full research checks have their own inputs.
The selected Python source set is sufficient for a Python build.

## Install a bundle

In a new application environment, select a compatible PyTorch first for
local inference. Install the wheel using its absolute path. The optional
extra brings in inference dependencies. Omit the extra for service clients.

```bash
set -- "$OUT/dist/"*.whl
python -m pip install "${1}[${MODELS}]"
cd "$OUT"
python -m pip check
ascendvox models
ascendvox doctor --files
```

A direct checkout install such as
`python -m pip install -Cmodels=whisper '.[whisper]'` combines these steps.
An extra alone leaves the default **source** selection in place. If the
selected models require incompatible library builds, use separate environments
and the [service clients](sdk.md#call-an-existing-service). See the tested
[Whisper](first-transcript.md) and [CosyVoice 2](first-speech.md) CPU setups.

## Release a component separately

Build the core once. A model team can build and check its own component
without any other model's checkout. In the following example both steps
use the same revision of the common files.

```bash
for PART in core whisper
do
  "$PY" -B -m build --no-isolation -Ccomponent="$PART" -o "$OUT/$PART" .
  python -B -S tools/check_dist.py --component "$PART" "$OUT/$PART"
done
python3.12 -m venv "$OUT/application"
. "$OUT/application/bin/activate"
python -m pip install --no-index "$OUT/core/"*.whl "$OUT/whisper/"*.whl
cd "$OUT"
ascendvox models
```

A component owns only its model files. It supplies no second CLI. Each
component pins the exact core version, and its record must match the common
source digest. Install the components together in the same environment and
site-packages directory. Use the matching extra on each component for local
inference. After installing both components, `python -m pip uninstall
ascendvox-whisper` leaves the CLI and synthesis provider in place. Restart
running processes after any install or upgrade.

For independent NVIDIA speech components, select one row below and
build those parts with the same loop. These are separate wheels in one
environment. For each model install the matching extra on the provider
wheel for inference. The shared libraries are ordinary dependencies.

| Provider | Required components including the provider |
| --- | --- |
| Parakeet | `core fastconformer transducer parakeet` |
| Nemotron | `core fastconformer transducer nemotron` |
| Canary | `core fastconformer canary` |

For example, from the checkout build and check the Parakeet artifacts
alone. The last command installs only the SDK code into a fresh environment.

```bash
"$PY" -B tools/check_sdk_builds.py --component parakeet --output "$OUT/asr" > "$OUT/asr.json"
python3.12 -m venv "$OUT/parakeet"
"$OUT/parakeet/bin/python" -m pip install --no-index "$OUT/asr/"*/*.whl
```

The core, libraries and providers each own distinct files. A provider
records its exact library versions and reviewed inventories. Removing
Parakeet leaves the transducer available to Nemotron. Remove a library
only when no remaining provider depends on it. Use `python -m pip check`
and `ascendvox doctor --files` after an update.

Keep bundles and components in **different environments**. They could otherwise
overwrite the same files. Do not bypass dependency resolution or install a
second distribution over an existing bundle. A local bundle cannot satisfy the
component's exact core requirement.

## Verify a release

Each distribution verifies selected native inventory pins, the common
inventory and mapped source bytes before staging. Independent archive
checks compare member paths, bytes, ownership records, notices, entry
points, dependencies and the wheel's `RECORD` to the chosen source.
`ascendvox doctor --files` compares installed code and data with provider
digests and package records. It also reports missing dependencies and exits
nonzero when no engine is ready. These local checks do not authenticate a
download. Check the origin and a trusted archive digest before installation.

The following offline tests use the build environment above, including
Python's `venv` and `ensurepip`. Each command stands alone. Choose the
scope of the release being tested.

```bash
"$PY" -B tools/check_sdk_builds.py --models whisper
"$PY" -B tools/check_sdk_builds.py --component cosyvoice2
"$PY" -B tools/check_sdk_builds.py --models nemotron,canary --matrix
"$PY" -B tools/check_sdk_builds.py --matrix --output "$OUT/verified" > "$OUT/verified.json"
"$PY" -B tools/check_sdk_builds.py --all-combinations > "$OUT/combinations.json"
```

Without flags the runner checks the default set and its components.
`--matrix` uses the integration list in `[tool.ascendvox-matrix]` or just
the selection passed through `--models`. It tests each selected model,
the joint bundle in both orders and all required components. The final
command also exercises every intermediate subset. With five models that
means 31 bundles plus eight components. Keep this exhaustive job separate
from a single provider's release checks as the list grows.

Each build uses a sparse checkout with invalid unselected inputs, compares
wheels produced by pip, the build frontend and the frozen sdist, then
installs into clean environments. The runner exercises both
entry points, client construction, independent upgrades and removals, damaged
files and conflict rejection. It corrupts temporary copies of the SDK,
provider records, dependency metadata, wheel checksums and frozen source
configuration. It also checks that recomputing the wheel's checksum table
cannot hide modifications from the source comparison. Only the verified
archives are retained.
The full-tree [source checks](rebuild.md) include the standard-library
contract tests. Add `--sdk-builds` to exercise a real failed sibling job
and then the integration matrix (`--matrix`). The exhaustive subset check
is available separately with `--all-combinations`.

Run the same failure test for a new model in the build environment.
It copies only the selected inputs and the two job runners, adds a
broken descriptor and runs real builds. The core, provider and single
bundle must survive. The three jobs requesting the broken provider
must fail and leave no artifacts. It also checks a transferred release,
a mismatched job and a damaged archive with an updated receipt.

```bash
"$PY" -IB tests/test_sdk_isolation.py parakeet
```

Save the JSON written to standard output with each accepted release. When
building a later version, add `--previous "$PREVIOUS_REPORT"` to compare
against a trusted prior matrix. Unchanged filenames must have identical
bytes for both archives. An independent release can omit unselected models.
Keep the same build tools and `SOURCE_DATE_EPOCH` for reproducibility.
If a filename conflicts, review the content and version before shipping.

## Keep release jobs independent

Give each model its own release check. A joint wheel depends on every
model named in that wheel. A model's separate release depends only on its
own checks and those of its required core and libraries. Run the full
matrix separately to check interoperability and upgrades.

```bash
models=whisper,cosyvoice2,parakeet,nemotron,canary
python -B -S tools/sdk_jobs.py --models "$models" --plan
"$PY" -B tools/sdk_jobs.py --models "$models" --output "$OUT/jobs"
```

`--plan` needs only model names. It emits a JSON `include` array with
the core, each provider component, each standalone model bundle and the
joint bundle. Add `--all-combinations` to include intermediate combinations.
In CI use one worker per entry and disable cancellation on sibling failure.
For each entry run `tools/check_sdk_builds.py` with `--component` or
`--models` from `option` and pass the complete `value` as one argument.
Keep the checkout and output directories separate. The component job
also builds and checks its required libraries. An implementation library
can be verified separately with e.g. `--component fastconformer`.

The local `--output` form runs each entry in its own process and continues
after a failed job. It writes `summary.json` and exits nonzero if any check
failed. Only successful entries have a `directory` with a verified
`dist/` and `report.json`. Before retaining a directory, the runner checks
the expected component set, copied sizes and digests, then verifies the
contents of each archive against the requested source selection. Use
`--previous` with a trusted
release report for immutable filename checks. A missing provider fails
both its individual jobs and every joint job that names it. Successful
unrelated results remain available for their own release decisions.
Nothing is uploaded by these commands.

To move one successful job between build and release hosts, copy its
directory intact. On the release host, use trusted sources at the same
revision and the same selection. For example, build one component on the
first host, then repeat the checks with only the standard library on the
second host.

```bash
"$PY" -B tools/sdk_jobs.py --component whisper --output "$OUT/whisper"
python -IBS tools/sdk_jobs.py --component whisper --verify "$OUT/whisper/001-component"
```

For a bundle, pass `--models` with exactly the names in that wheel and
the `directory` for the matching `models` row of `summary.json`. For a
library, use `--component` with its name. The release check needs neither
an installer nor sibling job results. Keep an independent record of
trusted checksums and use `--previous` to detect a reused filename with
different contents. A report shipped alongside an archive cannot
establish its origin.

## Test an installed model without a source checkout

The build matrix uses clean environments without PyTorch to check packaging.
Use the model's own inference environment for its numerical and service
tests. Install the selected bundle or the core and matching components.
Include that model's inference dependencies. The following example copies
only the Whisper test programs and their fixtures to a clean directory.
Set `APP_PY` to the absolute path of the interpreter under test.

```bash
TESTS="$(mktemp -d)"
python -B -S tools/check_models.py whisper --installed --inputs > "$TESTS/paths"
tar -cf - -T "$TESTS/paths" | tar -xf - -C "$TESTS"
(
  cd "$TESTS"
  "$APP_PY" -IB tools/check_models.py whisper --installed > result.json
)
```

Substitute `cosyvoice2`, `parakeet`, `nemotron` or `canary` in both commands.
Run one check per family when validating a joint installation. The runner checks the installed
file records and selected dependencies. It starts the tests outside the
checkout and points their `app/` directory at the verified wheel runtime.
Inspect the versions, failures and skip counts in the JSON result. A skipped
test contributes no evidence for its optional backend or checkpoint.
Keep the [native kit and source checks](rebuild.md) for those deliverables.

## Add a family

1. Pick a stable lowercase family ID. Start every underscore-separated
   segment with a letter. Export `PROVIDER` in `ascendvox/_<family>.py`
   and `ROUTES` in `models/<family>/__init__.py`. Follow the
   [adapter contract](adapters.md). Keep inference dependencies lazy.
2. Map each runtime destination to its source in [the shared map](../deployment/layout.json).
   New components pin only their own files. The build verifies the
   [common inventory](../deployment/sdk/core.sha256) separately.
   For shared implementation code, assign one library owner with
   `"role": "library"` and include its name in each consumer's `libraries`.
   Libraries depend only on the core. Keep model dependencies and release
   decisions with the provider.
3. Add `deployment/sdk/<family>.json`. The [Parakeet descriptor](../deployment/sdk/parakeet.json)
   shows how to bind an inventory with `inventory_sha256`, list shared code,
   declare an independent version, requirements, data files and notices.
   Older native inventories such as [CosyVoice 2](../deployment/sdk/cosyvoice2.json)
   include the exact common entries and pin the inventory in the native builder.
   The layout digest covers the selected destination-to-source
   object in the canonical encoding in [sdk_manifest.py](../deployment/sdk_manifest.py).
   This binds paths as well as bytes. The legacy Whisper inventory also
   covers native and external files outside the Python distribution.
4. Check `--component <family>`, `--models <family>` and the desired joint
   combinations. Add tests in [check_models.py](../tools/check_models.py).
   Include a provider in `[tool.ascendvox-matrix]` for integration coverage.
   Install and test real checkpoints separately. Only add the
   family to the default list after acceptance. A model release increments
   its descriptor version independently. A common file change requires a
   new core version and renewed compatibility checks for affected components.
   Publish each released version with a unique, immutable set of bytes.
