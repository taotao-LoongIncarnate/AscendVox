# Packages and compatibility

[中文](components.zh-CN.md) · [Build from source](python-builds.md) · [One inference request](start.md) · [Release checks](maintenance.md)

## Select one installation form per environment

| Directory in the staged SDK | What pip installs | Use |
| --- | --- | --- |
| `standalone/FAMILY/` | One `ascendvox` wheel with one provider and its required libraries | Deploy just that model |
| `components/` | A core wheel, model distributions and shared libraries | Install or remove one provider without replacing the others |
| `bundle/` | One `ascendvox` wheel for the admitted combination | Deploy an immutable set together |

All forms use `import ascendvox` and the `ascendvox` CLI. A bundled wheel, including a standalone, owns the same distribution as the core. Never expose two forms to a resolver or mix them in one venv. Keep the original wheel names, including any local version suffix. The distributions are available from release directories. No package index upload is assumed.

## Component versions

This table tracks source builds. The dev2 download still contains `ascendvox-whisper` 0.1.0.dev3. Check its own `compatibility.json` when installing it.

| Distribution | Version | Required AscendVox dependencies |
| --- | --- | --- |
| `ascendvox` | 0.1.0.dev2 | Core, registry and CLI |
| `ascendvox-whisper` | 0.1.0.dev4 | Core |
| `ascendvox-cosyvoice2` | 0.1.0.dev4 | Core |
| `ascendvox-parakeet` | 0.1.0.dev8 | Core, FastConformer and transducer |
| `ascendvox-nemotron` | 0.1.0.dev8 | Core, FastConformer and transducer |
| `ascendvox-canary` | 0.1.0.dev8 | Core and FastConformer |
| `ascendvox-fastconformer` | 0.1.0.dev8 | Shared encoder implementation |
| `ascendvox-transducer` | 0.1.0.dev4 | Shared decoder implementation |

The component metadata pins the compatible core and direct libraries with `===`. Libraries have no CLI and do not register a model. `compatibility.json` in each release is the machine-readable map of actual versions, wheels, digests, extras and required libraries. `constraints.txt` fixes the **split** set only. The sdist for each component declares its own PEP 621 metadata. The root uses a PEP 517 backend to select the distribution to build.

## Check the directory

Set `REL` to an absolute staged SDK directory and `LEDGER` to the SHA256 of its `SHA256SUMS` received through a trusted channel. Retain that trusted record. A checksum file alone cannot authenticate its own publisher. In the full matching checkout the following validates the set, including the inventory of permitted files. For a scoped release pass the same `--models` or `--component` used to build it.

```bash
printf '%s  %s\n' "$LEDGER" "$REL/SHA256SUMS" | sha256sum --check --strict -
(cd "$REL" && sha256sum --check --strict --quiet SHA256SUMS)
python3.12 -IBS tools/release_sdk.py --verify "$REL"
```

Stop on any failure. Use a private, read-only release directory. Do not extract unverified input over a live installation.

## Add, remove and restore code

A fresh CPython 3.11 or 3.12 environment on Linux suffices for code-only inspection. Use one reviewed directory as the only wheel source. In this example pip brings in the core and both shared libraries. Removing Parakeet leaves Canary and the shared encoder operational. Remove a library only after its last consumer has been removed.

```bash
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/env"
. "$WORK/env/bin/activate"
cd "$WORK"
python -Im pip install --no-index --only-binary=:all: --find-links "$REL/components" \
  -c "$REL/constraints.txt" ascendvox-parakeet===0.1.0.dev8 ascendvox-canary===0.1.0.dev8
python -Im pip check
ascendvox models
python -Im pip uninstall -y ascendvox-parakeet
python -Im pip uninstall -y ascendvox-transducer
python -Im pip check
python -IBc 'from ascendvox.registry import verify_installation; print(verify_installation())'
python -Im pip install --no-index --only-binary=:all: --find-links "$REL/components" \
  --require-hashes -r "$REL/locks/components.lock"
python -Im pip check
ascendvox models
```

The last install restores **all code in this release** without installing a tensor framework. To remove the entire SDK, uninstall models first, then unused libraries, then `ascendvox`. A disposable venv can simply be retired. Never manually delete files from a shared Python package.

## Inference stacks

| Profile | CPU on x86-64 | Ascend on ARM64 |
| --- | --- | --- |
| Python | CPython 3.12 | CPython 3.11 |
| Whisper | torch 2.9.0+cpu | torch 2.9.0 and torch-npu 2.9.0 |
| CosyVoice 2 | torch and torchaudio 2.7.1+cpu | torch and torchaudio 2.9.0 plus torch-npu 2.9.0 |
| Parakeet, Nemotron Speech, Canary | torch 2.7.1+cpu | torch 2.9.0 and torch-npu 2.9.0 |
| Hardware | CPU development and checks | 910B3, CANN 8.5.1 and a compatible driver |

Use the [deployment steps](installation.md) to install dependencies, then [run an example](start.md). A provider exposes `[cpu]` and `[ascend]`. A standalone or bundle exposes `[FAMILY-cpu]` and `[FAMILY-ascend]`. The earlier unqualified `[FAMILY]` extra remains available for managed stacks. Use the target-specific locks for reproducible installs. The CPU-only wheels are obtained from the CPU index. The Ascend wheels are different artifacts.

Keep Whisper's CPU stack separate from the 2.7.1 workers. Installing incompatible extras together must fail. Do not bypass pip's resolver. For compatible providers, supply their hash-locked requirements together in **one** transaction and run `pip check`, `verify_installation()` and each model probe afterwards. A registered provider may be visible before its inference dependencies are installed.

## Upgrades

Retain a complete previous environment and its input ledger. Prepare a new environment from the new catalog. Exact core/library constraints may require updating the affected providers as a group. Compare nominal and actual execution IDs and change traffic only after a real request. See [rollback](maintenance.md#rollback) for reversing the switch.
