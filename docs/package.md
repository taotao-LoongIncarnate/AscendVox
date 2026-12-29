# AscendVox

Local speech recognition, streaming, synthesis and speech translation on
Huawei Ascend or Linux CPU. Use the same Python SDK and command line with
one model or several. No checkpoint, driver, CANN installation or compiled
operator is embedded.

## Choose a distribution

* A standalone wheel includes the core and its model. A combined wheel
  has a selected set of models. Install a single wheel of this kind in a
  fresh environment. Select a qualified extra such as
  `[whisper-cpu]` or `[cosyvoice2-ascend]`.
* For incremental installs use the plain `ascendvox` core with
  `ascendvox-whisper`, `ascendvox-cosyvoice2`, `ascendvox-parakeet`,
  `ascendvox-nemotron` or `ascendvox-canary`. The resolver brings in
  the matching core and required shared libraries. Use `[cpu]` or
  `[ascend]` on each model distribution for inference.
* Keep the two formats in separate environments. Use the release's
  hash-locked CPU or ARM64 wheels. Install conflicting PyTorch profiles
  in separate processes and environments. Discovery and HTTP clients
  work without local inference dependencies.

## Check your installation

Run `ascendvox models`, then `ascendvox doctor FAMILY --files --probe`.
An empty core reports no models. Dependency checks and CPU probes do
not open a checkpoint. Use `--npu` only with one authorized, idle device.
For example, with Parakeet and a licensed local checkpoint, run
`ascendvox inspect parakeet model.nemo --analyze`, then
`ascendvox transcribe --family parakeet model.nemo clip.wav --device cpu`.
Use `ascendvox parakeet transcribe --help` for model-specific controls.

See the [project](https://github.com/taotao-LoongIncarnate/AscendVox)
for model choices, verified downloads and the versioned deployment guides.
AscendVox-authored code is MIT licensed. See LICENSE and NOTICE.md for
third-party terms and acknowledgments. Model licenses and voice permissions
are separate.
