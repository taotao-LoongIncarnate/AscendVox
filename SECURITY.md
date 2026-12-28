# Safe deployment and reporting

Use an authenticated, private channel to the maintainer for security reports.
Where available, use GitHub private vulnerability reporting. Avoid public
issues containing exploits, customer recordings, request bodies, machine
addresses, registry contents or tokens. Include the affected version,
platform, impact and a minimal reproduction with synthetic data. No response
time or supported release lifetime is guaranteed for this development preview.

## Before importing a model

* Use an export from a trusted source. Obtain the expected revision and
  hashes independently. Keep the verified snapshot read-only. A local hash
  binds bytes to a result, it does not establish a publisher's identity.
* Use the documented importers. Avoid arbitrary Python code, untrusted
  serialized objects and external checkpoint plugins. Run conversion under
  a dedicated account with bounded RAM, disk and CPU. Fail closed on
  unsupported formats or mismatched frontends.
* Separate cache and output directories by user, authorization scope, model
  and build. Never reuse a calibration table, graph or voice pack with an
  incompatible owner. Require the expected model identity on later loads.

## Before serving

* Bind to loopback for local use. Authenticate remote callers, terminate TLS
  at a trusted gateway and enforce tenant isolation, request size and time
  limits. Protect administrative, debug, listening and metrics endpoints.
  Pass tokens using restricted files. Do not place them in URLs or logs.
* Obtain authorization for recordings, voice cloning, conversion, speaker
  comparison and the intended use of generated audio. Limit retention of
  transcripts, prompt features and synthesized speech. Treat them as sensitive.
  Review usage restrictions for each checkpoint and derivative.
* Use a dedicated process and private storage for each trust domain. Mount
  model directories read-only. Expose only the required device, application
  port and output directory. Do not mount a Docker socket. Inspect artifacts
  and verify inventories before execution.
* Use the [ASR](docs/acceptance.md) and [TTS](docs/cosyvoice2-accept.md)
  acceptance procedures under the intended load. Verify cancellation, drain,
  restart, rejection, resource limits and output integrity after upgrades.
