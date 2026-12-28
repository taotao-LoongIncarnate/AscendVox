# Qualifying a deployment

Before serving traffic, record the model, workload and service objectives
you intend to support. The [910B3 comparison](ascend-910b3.md) provides a
starting point for a specific set of checkpoints. A sustained service test
adds the client, network, queues, resource limits and recovery behavior.

| Owner | What to check | Evidence to keep |
| --- | --- | --- |
| Release maintainer | Build and install each distribution outside the source tree. Exercise upgrades, CLI, SDK and rollback. | Tag, checksums, dependency versions, CI results and documented limitations |
| Model maintainer | Compare the target checkpoint to the same model and settings before integration. Include private fine-tunes only in their authorized environment. | Weight identity, precision, executed operators, fallback events, output quality and timings |
| Independent reviewer | Recompute quality, workload completeness, windowed latency and throughput from the recorded run. | Paired deltas, missing or failed cases, sample counts and uncertainty |
| Service operator | Replay representative workloads on the intended host. Confirm access controls and recovery before routing real traffic. | Declared thresholds, duration, observed limits and a rollback decision |

## A repeatable acceptance run

1. **Freeze the inputs.** Choose an independent evaluation set. Record each
   language, duration band, codec and traffic pattern. Separate calibration
   and evaluation. Compare the same model and request schedule on the same
   hardware, reversing the order where possible.
2. **Check outputs.** For [recognition](acceptance.md), inspect WER or CER
   by language, empty and truncated responses, repeated text and revisions
   between interim and final results. Check translation directions with
   qualified reviewers. For [synthesis](cosyvoice2-accept.md), check
   intelligibility, numbers, speaker consistency and playback gaps with
   authorized voices and listeners.
3. **Measure end to end.** Report cold and warm starts separately. Include
   every scheduled request, queue time, rejections, retries, first useful
   response, final output, P50/P95/P99 and drain time. Count accepted audio
   per wall second. State concurrent active sessions as well as connections.
   Set the required time window and pass criteria before running the test.
   Keep the worst window and every failed window with the aggregate.
4. **Exercise operation.** Ramp up to the proposed load and hold it through
   representative peaks and idle periods. Test cancellation, lost clients,
   timeouts, shutdown, restart and resource exhaustion. Check that queues
   drain, memory stabilizes and sessions remain isolated. Follow the
   [security guide](../SECURITY.md).
5. **Decide per deployment.** Keep the working release and its registry
   available. If a target misses its declared objective, route it back,
   retain the failure evidence and retest the corrected combination.
   Recheck when the model, precision, bundle or driver changes.

Publish only aggregate results suitable for sharing. Keep private checkpoints,
user recordings, transcripts, credentials and internal host details out of
issues, commits and CI logs.
