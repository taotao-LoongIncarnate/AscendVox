"""Optional integration of the Python OpenAI client, Node adapter and native TTS server.

Run as a script with Node 20+ and openai installed. No model or external account
is needed. Pass --stage RUNTIME and --wav FILE to replay a local test utterance.
"""
from argparse import ArgumentParser
from contextlib import closing
from io import BytesIO
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Thread
import wave


def pcm_data(path):
    if not path:
        return b"\x01\x02\x03\x04" * 1200
    with wave.open(str(path)) as stream:
        assert stream.getparams()[:3] == (1, 2, 24000)
        return stream.readframes(stream.getnframes())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(args.stage / "app" if args.stage else root))
    import openai
    from serving.tts import TTSHTTPServer

    pcm = pcm_data(args.wav)
    assert len(pcm) >= 2400
    jobs = []

    class Replay:
        sample_rate = 24000

        def list_available_spks(self):
            return ["demo"]

        def synthesize(self, **job):
            jobs.append(job)
            yield pcm[:1200]
            yield pcm[1200:]

    key = secrets.token_hex(32)
    with TTSHTTPServer(Replay(), port=0) as server:
        server.token = key.encode("ascii")
        thread = Thread(target=server.serve_forever, args=(.02,))
        script = root / "examples/cosyvoice2-speech.mjs"
        program = """
            import { createServer } from "node:http";
            const { speechHandler } = await import(process.argv[1]);
            const s = createServer(speechHandler({ upstream:Number(process.argv[2]) }));
            s.listen(0, "127.0.0.1", () => console.log(s.address().port));
        """
        node = subprocess.Popen(["node", "--input-type=module", "-e", program, script.as_uri(),
                                 str(server.server_address[1])], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, text=True)
        thread.start()
        try:
            with closing(node.stdout):
                port = int(node.stdout.readline())
            with openai.OpenAI(api_key=key, base_url=f"http://127.0.0.1:{port}/v1",
                               http_client=openai.DefaultHttpxClient(trust_env=False, timeout=10),
                               max_retries=0) as client:
                speech = client.audio.speech
                order = dict(model="cosyvoice2", input="Adé, your refund is ₦20.05.", voice="demo",
                             extra_body={"seed": 1111, "text_language": "en-NG"})
                with speech.with_streaming_response.create(**order, response_format="pcm") as r:
                    assert b"".join(r.iter_bytes()) == pcm
                wav = speech.create(**order, response_format="wav", instructions="Read calmly.")
                with wave.open(BytesIO(wav.content)) as f:
                    assert f.getparams()[:3] == (1, 2, 24000)
                    assert f.readframes(f.getnframes()) == pcm
                assert len(jobs) == 2
                assert jobs[0]["text"] == order["input"] and jobs[0]["text_language"] == "en-NG"
                assert jobs[0]["seed"] == 1111 and jobs[0]["stream"] and jobs[0]["mode"] == "cross_lingual"
                assert jobs[1]["instruct_text"] == "Read calmly." and jobs[1]["mode"] == "instruct2"
                assert not jobs[1]["stream"]
                try:
                    speech.create(**order, response_format="mp3")
                except openai.BadRequestError as exc:
                    assert exc.param == "response_format"
                else:
                    raise AssertionError("MP3 was incorrectly accepted")
                assert len(jobs) == 2
                print("Local speech SDK", openai.__version__, "PCM and WAV bytes", len(pcm),
                      "instruction mapping, language, seed and HTTP 400 OK")
        finally:
            node.terminate()
            server.shutdown()
            thread.join()
            node.wait(timeout=5)


if __name__ == "__main__":
    main()
