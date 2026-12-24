# Build AscendVox

Run the commands from the repository root using Python 3.11 or 3.12 with assertions enabled. Each build needs a new output directory.

## Native runtime

```bash
python -B tools/check_release.py
python -B tools/build_release.py --output dist-native
```

The checks use the standard library. They validate the pinned runtime files, compile Python sources, check the protocol and verify the benchmark totals. The builder restores two identical configuration directories from [model-assets](../model-assets/) because Windows reserves the name `aux`.

Use `dist-native/app/` for execution. The same files are available in `dist-native/app.tgz` with an adjacent SHA-256 digest. The target host needs Linux ARM64, CANN 8.5.1, Python 3.11 and the [runtime dependencies](image/requirements.lock). Load the CANN environment and expose one 910B3.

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
```

The builder verifies six CANN layers and 37 Python wheels before assembling the image. With a populated cache, omit `--download`. Use `--cache /path/to/cann --wheels /path/to/wheels` for an existing cache.

| Output in `dist/` | Purpose |
| --- | --- |
| `ascendvox-arm64.tar` | Docker image tagged `ascendvox:arm64` |
| `image.json` and `SHA256SUMS` | Image ID, artifact digests and build metadata |
| `deploy.sh` | Load the verified image, bind one device and manage the service |
| `verify_release.py` | Verify the image, layer digests, application content and permissions |
| `verify_container.sh` | Exercise the container on the target host. Add `--npu` for a device check |
| `app.tgz` and `app.sha256` | Native runtime and digest |

Copy the complete directory to the target host. Keep the generated deployment script, archive and image metadata together. Follow the [deployment guide](../docs/deployment.md) to start a service.
