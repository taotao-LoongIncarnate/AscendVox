# Submit recordings to a running Whisper service

Use `protocol="orders"` when a compatible Direct batch API already owns
the model. This client is included in the [Whisper build](python-builds.md).
It uses the standard library for paths, streams and WAV bytes. NumPy is
optional for array input.

| Input | Whisper protocol | How to submit it |
| --- | --- | --- |
| Complete WAV recordings | `orders` | Upload a file or a collection in input order |
| One raw PCM16LE utterance up to 30 seconds | [`http`](sdk.md) | Pass bytes without the WAV header |
| New chunks of a live utterance | [`short`](customer-pool.md) | Open and finish a short session |

## Connect to a service you trust

The service owner needs a Direct installation with the `api` command and
a compatible, locally measured batch tuning directory. In that installation,
`bash start.sh api /data/tuned --language en --port 0` prints a ready event
with the allocated port. Keep this unauthenticated interface on a trusted
loopback network. Obtain the full model ID from your verified registration.
Avoid deriving it from the endpoint you are checking.

Set `ORDER_PORT` and `MODEL_ID` before running this example. The ID starts
with `wsp-` or `lv3-` and includes all 64 lowercase hexadecimal digits.
Use a language registered at that service.

```python
import os
import ascendvox as av

with av.open_client(
    "whisper", protocol="orders", port=int(os.environ["ORDER_PORT"]),
    expected_id=os.environ["MODEL_ID"], language="en", timeout=120,
) as client:
    print(client.route, client.max_seconds, client.max_upload_bytes)
    segments, info = client.transcribe("call.wav")
    for part in segments:
        print(part.start, part.end, part.text)
    print(info.request_id, info.timestamp_basis)

    paths = ["a.wav", "b.wav"]
    for path, result in zip(paths, client.transcribe_many(paths, workers=2), strict=True):
        parts, receipt = result
        print(path, receipt.request_id, receipt.text)
```

The client checks the model, route and local port on `/health` and sends
the expected identity with each upload. It attaches to a running service
and leaves that service running on exit. Starting and tuning processes
or submitting a single indivisible local order requires the separate
Direct tools and their matching inputs. The Python wheel contains the
attachment client, without the installer, tuning data or model weights.

## Input and failure handling

* Start with mono 16 kHz PCM16 WAV files. You can also pass WAV bytes,
  a binary stream at its current position, or a one-dimensional mono
  16 kHz array of signed int16 or normalized float32 samples. Keep each
  stream independent. The server determines file size and duration limits.
* `transcribe_many` issues bounded, concurrent HTTP uploads. The server
  may group requests. Results arrive in input order. For multiple prompts
  pass a list of files and a matching `languages=[...]` list.
* Slice times describe audio boundaries. Use [the local SDK](sdk.md)
  when you need supported word alignment or language detection.
* A failed call raises by default. With `return_exceptions=True`, check
  each result before unpacking it and retain the input index alongside
  any error. A timeout can occur after server admission. The client does
  not replay the upload. Reconcile outstanding work before retrying it.
