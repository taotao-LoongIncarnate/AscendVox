# Build AscendVox

Run the commands from the repository root using Python 3.11 or 3.12 with assertions enabled. Each build needs a new output directory.

## Source checkout

Use the source-only checks in a fresh source checkout. They exercise the registration contract with temporary synthetic inputs, verify release pins and recompute the historical totals. No compiler, runtime binary, model, installed package or download is required.

```bash
python -B -S tools/check_research.py
```

See the [exact fetch and generation steps](../docs/rebuild.md#3-assemble-whisper) for the historical input revision. For a native rebuild, set `UPSTREAM` to a separate local tree of AscendVox revision `ddcee51df2f29c488bbcd78bb28e89a26d46d76a`. Set `STAGE` to a new directory outside both repositories. The staging tool reads only 33 pinned inputs from that tree, compares the offline component sources and regenerates the two zipapps. Do not copy a full working directory or add the staged tree to Git.

```bash
python -B -S tools/stage_runtime.py --upstream "$UPSTREAM" --output "$STAGE"
cd "$STAGE"
```

Run the following release commands only in the staged build tree. Image assembly and hardware use are separate tasks.

[Architecture validation and rollback](../docs/rebuild.md) lists the additional checks for the source checkout, staged app and application layer. Runtime package names and historical kernel destinations are declared in [the layout map](../deployment/layout.json). Both are maintained in the source checkout.

## Native runtime

```bash
python -B tools/check_release.py
python -B tools/build_release.py --output dist-native
```

The checks use the standard library. They validate the pinned runtime files, compile Python sources, check the protocol and verify the benchmark totals. The builder restores two identical configuration directories from `model-assets/` in the build tree because Windows reserves the name `aux`.

Use `dist-native/app/` for execution. The same files are available in `dist-native/app.tgz` with an adjacent SHA-256 digest. The target host needs Linux ARM64, CANN 8.5.1, Python 3.11 and the [runtime dependencies](../deployment/image/requirements.lock). Load the CANN environment and expose one 910B3.

```bash
cd dist-native/app
bash start.sh doctor --target
bash start.sh doctor --npu
bash start.sh register --source /srv/models/my-whisper --registry /srv/state/models
```

Use `bash start.sh` for foreground commands in the [deployment guide](../docs/deployment.md). Supply native paths for weights, manifests and state.

## ARM64 Docker image

Allow at least 12 GB for the download cache, temporary files and output.

```bash
python -m pip install packaging==24.1
python -B tools/build_release.py --image --download --output dist
python -B dist/verify_release.py --deep
sha256sum dist/SHA256SUMS
```

The builder verifies six CANN layers and 38 Python wheels before assembling the image. With a populated cache, omit `--download`. Use `--cache /path/to/cann --wheels /path/to/wheels` for an existing cache. To build only the verified dependency layer for the [offline field kit](../docs/field.md), use `python -B deployment/image/dependencies.py --wheels /path/to/wheels --output /new/layer`. The image and field kit builders enforce the same uncompressed layer digest.

| Output in `dist/` | Purpose |
| --- | --- |
| `ascendvox-arm64.tar` | Docker image tagged `ascendvox:registered-arm64` |
| `image.json` and `SHA256SUMS` | Image ID, artifact digests and build metadata |
| `deploy.sh` | Load the verified image, bind one device and manage the service |
| `verify_release.py` | Verify the image, layer digests, application content and permissions |
| `verify_container.sh` | Check all artifacts and run the target stack and SDK with temporary mounts. Add `--npu` for a device check |
| `app.tgz` and `app.sha256` | Native runtime and digest |

Copy the complete directory to the target host. Give the operator the digest of `dist/SHA256SUMS` through a trusted channel. Keep an approved copy of `verify_release.py` available separately. On a verification host with Python 3.10 or newer run the following before loading the image.

```bash
python3 -IBS /trusted/verify_release.py --directory dist --deep \
  --expected-manifest-sha256 "$RELEASE_SHA256"
```

The verifier requires the eleven listed artifacts from this build. It checks their individual digests, the CANN layer order, the approved ARM64 dependency layer, the application files, the image configuration and the generated launcher. Deep mode decompresses all eight layers. It also checks the installed Python distribution metadata, native library architecture and embedded locks against the supplied package list. This works without Docker, a card or network access. A self-consistent bundle still needs an independent source check. Follow the [deployment guide](../docs/deployment.md) for target-host verification.

## Local checks for registered models

Run from the source root. First follow the [registration guide](../docs/registered-performance.md) with local paths. Use a different folder for each run. The checks never contact a device.

```bash
python -B tools/test_registered.py
ID=lv3-REPLACE_WITH_COMPLETE_ID
REG="/srv/state/models/$ID"
CAL="/srv/state/startup-$ID"
python -B tools/check_registered_paths.py --registered "$REG" --expect-id "$ID" --calibration "$CAL"
python -B tools/check_registered_loopback.py --registered "$REG" --expect-id "$ID" \
  --calibration "$CAL" --manifest /srv/eval/clips.jsonl --run /srv/state/local-http01
python -B tools/check_registered_cpu.py --registered "$REG" --expect-id "$ID" \
  --calibration "$CAL" --run /srv/state/local-cpu01
```

* The path test validates the native source and library bindings, both service listeners' shared route and the offline loader and planner. It never loads the native libraries.
* The loopback test uses the HTTP server and client with a simulated inference worker. Use distinct 2–4 second WAV recordings outside the startup set. The test checks request isolation, connection reuse, model and language validation, and shutdown. Elapsed time here cannot establish capacity.
* The CPU test needs a local PyTorch build with FP16 support, Transformers, NumPy and safetensors. It loads the full checkpoint, derives its calibration parameters, checks packing and repeats a reference decode. Allow sufficient memory and time for a full Large-v3 model. Use `--profile short144` or `--profile fast` to exercise only one path.

Keep local check reports separate from 910B3 evidence. To measure real acceleration, use `replay-registered` and `compare-registered` on runs from the same model and recording set.
