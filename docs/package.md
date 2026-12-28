# AscendVox

Use the same Python SDK and the `ascendvox` command with one speech model
or several. This development build contains local Python code. Model
weights, device drivers, CANN, compiled kernels and images are separate.

* A bundle includes the SDK and the selected providers. A standalone
  component installs alongside the matching core in one environment.
  Install only one of these packaging formats in an environment.
* Use `ascendvox models` to see what is installed. An empty core has no
  providers. Client calls and model discovery work without PyTorch.
* For local inference, select a compatible PyTorch build. Install the
  matching extra on the bundle or model component, such as `[whisper]`
  for transcription or `[cosyvoice2]` for speech synthesis. Choose
  `[parakeet]`, `[nemotron]` or `[canary]` for the corresponding NVIDIA provider.
* Run `ascendvox doctor --files` to check installed files and dependencies.
  A separate `--probe` tests CPU libraries. Neither opens a checkpoint.
* Use `ascendvox transcribe --help` or `ascendvox synthesize --help` when
  the corresponding provider is installed.
* For example, with Parakeet installed, run
  `ascendvox inspect parakeet model.nemo --analyze`, then
  `ascendvox transcribe --family parakeet model.nemo clip.wav --device cpu`.
  The native commands, such as `ascendvox parakeet transcribe --help`,
  expose model-specific tuning and acceleration controls.

AscendVox-authored code is MIT licensed. See LICENSE and NOTICE.md in this distribution for the terms and third-party acknowledgments.

Follow the deployment guide from the same source revision. Check each
model's terms and obtain permission to process recordings and voices.
