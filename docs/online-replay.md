# Verify a registered Whisper service

Use a dedicated instance. The verifier owns both listeners for the duration
of the check and the replay below stops that instance. Run on its host in a
[staged Whisper tree](rebuild.md). Keep recordings and output outside the
tree. An offline manifest supplies a unique ID and one complete mono,
16 kHz PCM16 recording per row, from 1 through 480,000 samples.

Set `REG` to the verified registration directory, `ORDER` to the manifest
and `OUT` to a private output directory. Use new subdirectories on each run.
Use absolute paths. Check the ID independently before starting.

## Compare one request at a time

```bash
ID=$(basename "$REG")
python -B app/asr.py verify-model --registered "$REG" --expect-id "$ID" \
  --device cpu --engine eager --manifest "$ORDER" --run "$OUT/check"
```

The tool runs an offline reference, starts a new two-listener service, checks
ownership, sends each recording to both `/v1/transcribe` listeners and stops
the service. Inspect the effective plan and `acceptance.json`. A successful
comparison exits 0. Different valid outputs exit 3. Missing evidence is a
failed check. This comparison alone does not exercise concurrent batching.

## Replay concurrent requests

First measure the single-item reference, then start the server in the same
terminal. Use identical checkpoint, language, precision and preprocessing.

```bash
python -B app/asr.py offline --registered "$REG" --expect-id "$ID" \
  --device cpu --engine eager --batch-size 1 --manifest "$ORDER" --run "$OUT/serial"
python -B app/asr.py online --registered "$REG" --expect-id "$ID" \
  --device cpu --engine eager --batch-size 4 --ports 0 0 --run "$OUT/live"
```

Wait for `ASR_READY`. In another terminal with the same variables run the
following for this dedicated instance only.

```bash
python -B -S tools/replay_online.py --owner "$OUT/live" --expect-id "$ID" \
  --device cpu --engine eager --manifest "$ORDER" --reference "$OUT/serial" \
  --clients 4 --repeats 2 --stop --require-width 2 --output "$OUT/replay"
```

The minimum-width condition checks the actual physical batch. A workload
with no overlap may fail this condition even if all transcripts match.
Retain the failure and revisit the load. For compatible registered direct
execution, set the server and replay to `--engine direct --device 910B3`
and omit the server batch size and replay width condition. Confirm the
owner, actual plan, graph and KV receipts. Keep eager and direct results
separate. Use the [registered model procedure](registered-performance.md)
for calibration. A tuned single-window test additionally needs the verified
calibration digest, full hit coverage and a valid final receipt after drain.

## Interpret results

* The service and verifier must agree on the CPU feature configuration,
  including `ASCENDVOX_EAGER_FRONTEND`. Start with the full feature window.
* Report successful, unfinished, rejected, lost and late replies. Reconcile
  client and server counters and require completion and shutdown receipts.
  Do not credit audio from a lost connection as delivered text.
* Use [tail latency](online-tail.md), [capacity](online-capacity.md),
  [stability](online-stability.md) and [quality](online-quality.md) together.
  Specify scheduling, seeds, client topology and per-window deadlines.
* These transactions carry complete recordings. Measure the
  [streaming SDK](whisper-stream.md) and the short-speech fixed profile with
  their own clocks, preview schedules and quality controls.
