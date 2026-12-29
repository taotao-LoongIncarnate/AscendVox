# Offline CPU containers

Build a Linux x86-64 image containing one model's Python dependencies using
Docker BuildKit. The model, recordings, customer files and build checkout stay
outside the image. The runtime defaults to UID and GID 65532 and does not
require network access. For an Ascend device, use the
[Whisper runtime](../../docs/deployment.md) or the
[CosyVoice 2 kit](../cosyvoice2/README.md) or
[NVIDIA speech guide](../../docs/nvidia-speech.md).

## Prepare a context

Run from the source root. Set `WHEEL` to the absolute path of a
[verified bundle wheel](../../docs/python-builds.md) containing your family
and `DIGEST` to its trusted SHA-256 from the build or release record.
Choose exactly one family per image from `whisper`, `cosyvoice2`, `parakeet`,
`nemotron` and `canary`. For the smallest context build the matching bundle
with `-Cmodels="$FAMILY"`. The preparer checks the selected family before any
download and the image verifies installed files. Each context needs its own
new directory outside your checkout.

```bash
export FAMILY=whisper
export WORK="$(mktemp -d)"
export IMAGE="ascendvox-local/$FAMILY:preview"
python3.12 -B -S deployment/cpu/prepare.py "$FAMILY" --sdk "$WHEEL" \
  --sha256 "$DIGEST" --download --output "$WORK/context"
```

Downloading needs CPython 3.12 with pip on x86-64 Linux. This step fetches
PyTorch wheels from the official CPU index and other wheels from PyPI,
using each exact hash in [whisper.lock](whisper.lock),
[cosyvoice2.lock](cosyvoice2.lock) or [parakeet.lock](parakeet.lock).
The last lock covers all three NVIDIA families. For a disconnected build, replace
`--download` with `--wheelhouse /path/to/verified-wheels`. Unlisted files
are ignored. The context contains the selected wheels and the
[Dockerfile](Dockerfile). Only send that context to your builder.

## Build and check

Load the pinned base image into the builder first. The pull below needs a
connection. Skip it if the base image is already available offline.
`--network=none` isolates build steps. The builder may still contact the
registry for base manifests.

```bash
docker pull "$(awk '/^FROM / {print $2}' deployment/cpu/Dockerfile)"
docker build --network=none -t "$IMAGE" "$WORK/context"
docker run --rm --read-only --network=none --tmpfs /tmp "$IMAGE" doctor "$FAMILY"
```

The build checks all hashes, runs `pip check` and exercises the CPU libraries
with `doctor --probe`. BuildKit mounts the two verified wheel directories read-only.
One resolver transaction installs the SDK and its stack into a single layer
so a VFS builder need not copy a second installed PyTorch tree. The wheel
provides the same Python and CLI entry points. Only the selected model's
dependencies are installed. The base layers and Python dependencies have their
own licenses. Review them before redistribution.

## Run a model

Choose dedicated input directories readable by that container user.
Mount only the intended files. Use an empty output directory writable by
that user, with ownership mapped by your container runtime. With rootless
Docker, make the corresponding host ID accessible or use a managed volume.
Avoid granting general read or write access to recordings and voice features.

For Whisper, place a Tiny.en export at `$INPUT/tiny.en` and a short recording
at `$INPUT/call.wav`. The temporary registration requires extra space.
Use a persistent private registry mount for repeated runs or larger models.

```bash
docker run --rm --network=none --read-only --tmpfs /tmp:size=1g \
  --mount "type=bind,src=$INPUT,dst=/input,readonly" "$IMAGE" \
  transcribe /input/tiny.en /input/call.wav --registry /tmp/registry \
  --device cpu --language en --word-timestamps
```

With the CosyVoice 2 image, use a complete checkpoint and an authorized
WAV with its matching transcript. The text in the example is visible in
process arguments. For sensitive requests, use a Python application or
an authenticated local service.

```bash
docker run --rm --network=none --read-only --tmpfs /tmp:size=1g \
  --mount "type=bind,src=$INPUT,dst=/input,readonly" \
  --mount "type=bind,src=$OUTPUT,dst=/out" "$IMAGE" \
  synthesize /input/CosyVoice2-0.5B --device cpu --seed 42 \
  --prompt-wav /input/ref.wav --prompt-text "$(cat "$INPUT/ref.txt")" \
  --text 'Please open the window and turn on the light.' --output /out/first.wav
```

The CPU images are intended for local registration and eager inference.
Extra native libraries, optional evaluation tools, online model downloads
and the device compiler are outside this image contract. See the
[verification scope](../../docs/evidence.md).
