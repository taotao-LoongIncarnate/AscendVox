# Contributing

For an isolated model change, follow the [component workflow](docs/maintenance.md#independent-changes). Include a handoff revision, compatibility impact, package hashes and exact tests. Review the [release and rollback checklist](docs/maintenance.md#release-checklist) for public-facing changes. To edit the offline site, see [the site build](docs/site/README.md).

Start with a minimal example of the task and its expected result.
For model integrations, follow the [adapter walkthrough](docs/adapters.md).
Keep the shared runtime independent of model dimensions, vocabulary,
prompt format and device-specific optimizations. Preserve existing CLI,
HTTP and Python signatures, including explicit failures and fallback reasons.

## Test the change

Run in a fresh source checkout with Python 3.11 or 3.12 and assertions enabled.
The first check is standard library only. The second needs NumPy and local
loopback sockets.

```bash
python -B -S tools/check_research.py
python -B tests/test_cpu.py
```

Install the relevant family in an isolated environment and run
`python -B tools/check_models.py whisper` or
`python -B tools/check_models.py cosyvoice2`. Inspect skipped checks.
For a build change, follow [rebuilding and verifying](docs/rebuild.md) and
test the staged product independently. Review mapped file changes before
refreshing digests. Include a regression test for the original failure.

## Prepare a review

* Explain who benefits, how to reproduce the behavior and what remains
  unverified. Keep numerical changes separate from packaging changes
  where practical. Provide a rollback path for deployment changes.
* Use synthetic input in tests. Keep weights, tokenizers, customer assets,
  calibration data, voice features, account details, network configuration,
  run logs, caches, built wheels and images outside the source tree.
* Record the model identity, runtime, device, precision, inputs, wall time,
  failures, latency distribution, throughput and quality measure for any
  performance claim. Report cold and warm runs separately. Use matched
  controls. See the [evidence guide](docs/evidence.md).
* Identify third-party sources and applicable terms. Check
  [notices](NOTICE.md) and [security guidance](SECURITY.md).
  Contribute only materials you can share under the [MIT License](LICENSE).
  Preserve applicable third-party terms and attribution.
