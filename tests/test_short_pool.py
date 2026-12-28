"""DirectKit status and persistent eager loopback fixtures, without SDK or model imports."""
from contextlib import ExitStack
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "examples"))
from short_pool import ShortPool, ClientError

MODEL = "wsp-" + "1"*64
PCM = b"\x10\x00"*32000


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, status, **fields):
        body = json.dumps(fields).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.server.seen.append((self.client_address, 0))
        self.send(200, ready=True, mode="eager", lane="shared", pid=self.server.pid,
                  languages=["en"], max_samples=64000)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.calls.append((self.headers.get_all("X-First-Preview"), sha256(raw).digest()))
        self.server.seen.append((self.client_address, len(raw)//2))
        if self.headers.get_all("X-Model-Id") != [MODEL]:
            return self.send(409, error="model_identity_mismatch")
        status = self.server.replies.pop(0) if self.server.replies else 200
        self.send(status, ok=status == 200, eos=status == 200, mode="eager", request_id=self.headers["X-Request-Id"],
                  language=self.headers["X-Language"], model_id=self.server.model_id, tokens=[3], text="fixture",
                  pcm_sha256="bad" if self.server.corrupt else sha256(raw).hexdigest(),
                  error={422:"no_eos", 429:"queue_full"}.get(status))


class PoolTest(unittest.TestCase):
    def setup_pool(self, workers=1, *, wide=False, boost=0):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.start = self.root / "start.sh"
        self.servers = []
        runs, ports = [], []
        for i in range(workers):
            folder = self.root / str(i)
            folder.mkdir()
            runs.append(str(folder))
            for _ in range(2):
                s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                self.servers.append(s)
                ports.append(s.server_port)
                s.seen, s.replies, s.pid, s.corrupt = [], [], 111+i, False
                s.calls = []
                s.model_id = MODEL
                t = threading.Thread(target=s.serve_forever, args=(.02,))
                t.start()
                self.addCleanup(t.join, 2)
                self.addCleanup(s.server_close)
                self.addCleanup(s.shutdown)
            ready = dict(model=MODEL, mode="eager", pid=111+i, ports=ports[-2:], languages=["en"],
                         execution_plan=dict(short_window={}, max_tokens=256), bound_model=dict(projection=51865))
            if wide:
                ready["wide_listener_limit"] = 132
            if boost:
                ready["execution_plan"]["preview_boost_ms"] = boost
            (folder / "ready.json").write_text(json.dumps(ready))
        info = dict(ok=True, state="ready", model_id=MODEL, ports=ports, run=runs[0], short_window=True)
        if workers == 2:
            info.update(workers=2, runs=runs)
        if wide:
            info.update(connections_per_port=128, wide_listener_limit=132)
        if boost:
            info["preview_boost_ms"] = boost
        self.start.write_text('[ "$1" = status ] || exit 2\ncat <<\'JSON\'\n' + json.dumps(info) + '\nJSON\n')
        return ShortPool(self.start, MODEL)

    def test_extended_pool_requires_matching_workers_and_opt_in(self):
        normal = self.setup_pool(2, wide=True)
        self.assertEqual(normal.connections_per_port, 64)
        pool = ShortPool(self.start, MODEL, connections_per_port=128)
        # Reserve 511 positions without creating 511 sockets or threads.
        pool.active = [128, 128, 128, 127]
        with pool.session("en") as session:
            self.assertEqual(session.listener, 3)
            with self.assertRaisesRegex(ClientError, "local_session_limit"), pool.session("en"):
                self.fail("over capacity")
        self.assertEqual(pool.active[3], 127)
        path = self.root/"1/ready.json"
        record = json.loads(path.read_bytes())
        del record["wide_listener_limit"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ClientError, "need_two_short_workers"):
            ShortPool(self.start, MODEL, connections_per_port=128)

    def test_balance_keepalive_and_release(self):
        pool = self.setup_pool(2)
        with ExitStack() as stack:
            sessions = [stack.enter_context(pool.session("en")) for _ in range(4)]
            self.assertEqual([s.listener for s in sessions], [0, 2, 1, 3])
            stream = sessions[0]
            stream.send(PCM[:32000], final=False)
            self.assertEqual(stream.send(PCM), "fixture")
            self.assertEqual([n for _, n in self.servers[0].seen], [0, 16000, 32000])
            self.assertEqual(len({socket for socket, _ in self.servers[0].seen}), 1)
        self.assertEqual(pool.active, [0]*4)

    def test_changed_process_bad_echo_and_rejected_input(self):
        pool = self.setup_pool()
        self.servers[0].pid += 1
        with self.assertRaisesRegex(ClientError, "owner_changed"), pool.session("en"):
            self.fail("changed service was accepted")
        self.servers[1].corrupt = True
        with pool.session("en") as stream:
            with self.assertRaises(ClientError):
                stream.send(PCM[:31998])
            with self.assertRaisesRegex(ClientError, "reply_mismatch"):
                stream.send(PCM)
        self.assertEqual(pool.active, [0, 0])

    def test_ordered_frames_and_optional_first_marker(self):
        pool = self.setup_pool(2, boost=24)
        raw = bytes(range(256))*500
        with pool.session("en") as stream:
            u = stream.utterance()
            emitted = []
            for start in range(0, len(raw), 960):  # 30 ms frames cross the first two boundaries
                end = min(len(raw), start + 960)
                reply = u.feed(raw[start:end], final=end == len(raw))
                if reply is not None:
                    emitted.append((end, reply))
            self.assertEqual(emitted, [(n, "fixture") for n in (32640, 64320, 96000, 128000)])
            with self.assertRaisesRegex(ClientError, "utterance_closed"):
                u.feed(b"", final=True)
            with self.assertRaisesRegex(ClientError, "invalid_first_preview"):
                stream.send(PCM, first_preview=True)
            self.assertEqual(stream.utterance().feed(PCM, final=True), "fixture")
        self.assertEqual(self.servers[0].calls,
                         [(["1"] if n == 32000 else None, sha256(raw[:n]).digest())
                          for n in (32000, 64000, 96000, 128000)] + [(None, sha256(PCM).digest())])

    def test_422_does_not_replay_first_frame_and_429_ends_utterance(self):
        pool = self.setup_pool(boost=24)
        self.servers[0].replies = [422, 200, 429]
        with pool.session("en") as stream:
            u = stream.utterance()
            for code in ("no_eos", None, "queue_full", "utterance_closed"):
                if code:
                    with self.assertRaisesRegex(ClientError, code):
                        u.feed(PCM[:32000])
                else:
                    self.assertEqual(u.feed(PCM[:32000]), "fixture")
        self.assertEqual([h for h, _ in self.servers[0].calls], [["1"], None, None])

    def test_frame_limits_cancel_and_final_flush_on_default_fifo(self):
        pool = self.setup_pool()
        with pool.session("en") as stream:
            u = stream.utterance()
            for invalid in (b"", b"1", 55, PCM):
                with self.assertRaisesRegex(ClientError, "invalid_pcm_frame"):
                    u.feed(invalid)
            with self.assertRaisesRegex(ClientError, "expected_1_to_4"):
                u.feed(PCM[:31998], final=True)
            for _ in range(4):
                u.feed(PCM[:32000])
            with self.assertRaisesRegex(ClientError, "expected_1_to_4"):
                u.feed(b"12")
            self.assertEqual(u.feed(b"", final=True), "fixture")
            u = stream.utterance()
            self.assertIsNone(u.feed(PCM[:3000]))
            u.cancel()
            with self.assertRaisesRegex(ClientError, "utterance_closed"):
                u.feed(PCM, final=True)
        self.assertEqual([n for _, n in self.servers[0].seen], [0, 16000, 32000, 48000, 64000])
        self.assertEqual([h for h, _ in self.servers[0].calls], [None]*4)

    def test_other_model_on_an_apparently_matching_port(self):
        pool = self.setup_pool()
        self.servers[0].model_id = "lv3-" + "2"*64
        with pool.session("en") as stream, self.assertRaisesRegex(ClientError, "model_identity_mismatch"):
            stream.send(PCM)

    def test_phone_and_wav_commands_against_local_service(self):
        self.setup_pool()
        pcma = b"\xd5"*16000
        base = [sys.executable, "-IBS", ROOT/"examples/phone_client.py", "-", "--codec", "pcma"]
        probe = json.loads(subprocess.check_output(base, input=pcma))
        self.assertEqual((probe["sent"], probe["output_samples_16k"]), (False, 32000))
        self.assertEqual(self.servers[0].calls, [])
        rows = subprocess.check_output(base + ["--start", self.start, "--expect-id", MODEL,
                                               "--language", "en"], input=pcma)
        first, final = map(json.loads, rows.splitlines())
        self.assertFalse(first["final"])
        self.assertEqual(first["input_samples_8k"], 8160)
        self.assertTrue(final["sent"] and final["final"])
        self.assertNotIn("text", final)
        self.assertEqual([n for _, n in self.servers[0].seen], [0, 16000, 32000])
        wav = self.root/"audio.wav"
        with wave.open(str(wav), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes(PCM)
        cmd = [sys.executable, "-IBS", ROOT/"examples/request_wav.py", wav]
        offline = json.loads(subprocess.check_output(cmd))
        self.assertFalse(offline["sent"])
        result = json.loads(subprocess.check_output(cmd + ["--model-id", MODEL, "--language", "en",
                                  "--port", str(self.servers[1].server_port)]))
        self.assertTrue(result["final_verified"])
        self.assertEqual(self.servers[1].calls, [(None, sha256(PCM).digest())])
        self.assertNotIn("text", result)

    def test_pipe_before_eof_with_422_then_final_and_no_429_retry(self):
        self.setup_pool(boost=24)
        self.servers[0].replies = [422, 200]
        self.servers[1].replies = [429]
        with wave.open(str(self.root / "clip.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes(PCM)
        line = json.dumps(dict(request_id="a", language="en", path="clip.wav")) + "\n"
        cmd = [sys.executable, "-IBS", ROOT/"examples/short_pool.py", "--start", self.start,
               "--expect-id", MODEL, "--manifest", "-", "--preview"]
        with subprocess.Popen(cmd, cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
            try:
                p.stdin.write(line)
                p.stdin.flush()
                self.assertTrue(select.select([p.stdout], [], [], 5)[0])
                first = json.loads(p.stdout.readline())
                self.assertEqual((first["status"], first["done"]), (422, False))
                p.stdin.write(line.replace('"a"', '"b"'))
                p.stdin.close()
                self.assertEqual(p.wait(timeout=5), 1)
                final, rejection = map(json.loads, p.stdout)
                self.assertTrue(final["ok"] and final["done"] and final["final"])
                self.assertNotIn("text", final)
                self.assertEqual((rejection["status"], rejection["done"]), (429, True))
                self.assertEqual([n for _, n in self.servers[1].seen], [0, 16000])
                self.assertEqual([h for h, _ in self.servers[0].calls], [["1"], None])
            finally:
                if p.poll() is None:
                    p.kill()


if __name__ == "__main__":
    unittest.main()
