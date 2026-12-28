"""Submit orders to one local AscendVox process. No third-party packages required.

    with Resident("/data/tuned") as client:
        one = client.submit("/data/first")
        two = client.submit("/data/new.csv")
        # Read two["output"] as JSON Lines. Match records by request_id.

For first use pass Resident(model, tune=samples, options=["--out", "/data/tuned"]).
The first submission includes startup. Later submissions reuse the same owner.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


class Resident:
    """One synchronous producer. The context manager sends EOF and waits for drain."""
    def __init__(self, source, *, tune=None, options=(), launcher=None):
        script = launcher or Path(__file__).resolve().parents[2] / "start.sh"
        self.command = ["bash", script, "resident", Path(source).expanduser().resolve()]
        if tune is not None:
            self.command.extend(["--tune", Path(tune).expanduser().resolve(), "--first-order"])
        self.options = list(options)
        self.proc = self.tuning = self.session = self.ready = self.exit = None
        self.submitted = 0
        self._incomplete = 0

    def __enter__(self):
        return self

    def _events(self):
        for line in self.proc.stdout:
            data = json.loads(line)
            kind = data["event"]
            if kind in ("tuning", "session", "ready", "exit"):
                setattr(self, kind, data)
            yield kind, data

    def submit(self, path, *, allow_incomplete=False):
        """Return a verified receipt. Only a caller checking each row may opt into incomplete orders."""
        order = Path(path).expanduser().resolve(strict=True)
        packet = os.fsencode(order)
        if b"\n" in packet or b"\r" in packet:
            raise ValueError("order paths must fit on one line")
        before = time.monotonic_ns()
        if self.proc is None:
            self.proc = subprocess.Popen([*self.command, order, *self.options],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        else:
            self.proc.stdin.write(packet + b"\n")
            self.proc.stdin.flush()
        for kind, data in self._events():
            if kind == "tuning" and data["status"] != "selected":
                raise RuntimeError("tuning: " + data["reason"])
            if kind == "rejected":
                raise RuntimeError("order rejected: " + data["reason"])
            if kind != "order":
                continue
            elapsed = (time.monotonic_ns() - before) / 1e9
            if data["index"] != self.submitted or not self.session:
                raise RuntimeError("unexpected receipt")
            output = Path(self.session["output_dir"]) / f"{self.submitted:03d}.jsonl"
            self.submitted += 1
            with output.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != data["output_sha256"]:
                    raise RuntimeError("output changed")
            if allow_incomplete and data["state"] == "incomplete":
                self._incomplete += 1
            elif data["state"] != "complete":
                raise RuntimeError(f"incomplete order, inspect {output}")
            return dict(data, output=str(output), submit_to_receipt_s=elapsed)
        raise RuntimeError((self.exit or {}).get("reason", "process ended before delivery"))

    def __exit__(self, exc_type, exc, tb):
        if self.proc is None:
            return
        with self.proc:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            for _ in self._events():
                pass
        if exc_type is not None:
            return
        code = 2 if self._incomplete else 0
        if (self.proc.returncode != code or not self.exit or self.exit["exit_code"] != code
                or self.exit["reported"] != self.submitted
                or self.exit.get("incomplete_orders", 0) != self._incomplete
                or (self._incomplete and (self.exit.get("submitted") != self.submitted
                    or self.exit.get("reason") not in ("eof", "idle")))):
            raise RuntimeError("session did not drain cleanly")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tuning_dir")
    parser.add_argument("orders", nargs="+")
    parser.add_argument("--language")
    args = parser.parse_args()
    opts = ["--language", args.language] if args.language else []
    with Resident(args.tuning_dir, options=opts) as client:
        for path in args.orders:
            print(json.dumps(client.submit(path)), flush=True)
    print(json.dumps(client.exit), flush=True)


if __name__ == "__main__":
    main()
