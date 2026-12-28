"""Bound the number of extra greedy steps between host checks for end-of-sequence."""
from __future__ import annotations

from .shape import identity, require

INTERVALS = (1, 2, 4, 8, 16)


def bind_interval(plan, interval):
    if interval is None:
        return
    require(plan["engine"]=="eager" and type(interval) is int and interval in INTERVALS
            and interval<=plan["max_tokens"],"invalid greedy EOS interval")
    plan["eos_interval"] = interval
    plan["graph_key"] = identity({k:v for k,v in plan.items() if k!="graph_key"})


class DecoderWork:
    """Reconstruct the work needed to deliver each batch from its raw token counts."""

    def __init__(self, plan):
        self.limit = plan["max_tokens"]
        self.interval = plan["eos_interval"]
        self.width = plan["batch_size"]
        require(plan["engine"]=="eager" and type(self.width) is int and 1<=self.width<=32
                and type(self.interval) is int and self.interval in INTERVALS
                and type(self.limit) is int and self.interval<=self.limit<=448,"invalid decoder plan")
        self.batches = self.rows = self.steps = self.checks = 0
        self.tail = self.row_steps = self.useful = self.tail_rows = 0

    def add(self, rows, *, observed):
        # Missing telemetry is a failure. Replaying a saved order is a separate operation.
        actual = self._work(rows)
        require(type(observed) is tuple and all(type(i) is int for i in observed)
                and observed==actual, "decoder steps or explicit host checks disagree with outputs")
        self._record(rows, actual)

    def _work(self, rows):
        require(1<=len(rows)<=self.width,"wrong physical decoder width")
        for r in rows:
            require(type(r["tokens"]) is list and type(r["eos"]) is bool
                    and (len(r["tokens"])<self.limit if r["eos"] else len(r["tokens"])==self.limit),
                    "invalid output length or EOS")
        finish = max(len(r["tokens"])+int(r["eos"]) for r in rows)
        k = self.interval
        steps = min(self.limit, ((finish+k-1)//k)*k)
        return k, steps, steps//k

    def _record(self, rows, work):
        _,steps,checks = work
        counts = [len(r["tokens"])+int(r["eos"]) for r in rows]
        self.batches += 1
        self.rows += len(rows)
        self.steps += steps
        self.checks += checks
        self.tail += steps-max(counts)
        self.row_steps += steps*len(rows)
        self.useful += sum(counts)
        self.tail_rows += (steps-max(counts))*len(rows)

    def replay(self, rows):
        from core.batching import chunked
        # The registered offline scheduler preserves stable ties. Never pad a tail batch.
        ordered = rows if self.width==1 else sorted(rows,key=lambda row:-row["samples"])
        for group in chunked(ordered,self.width):
            self._record(group,self._work(group))

    def summary(self):
        return dict(interval=self.interval,limit=self.limit,batches=self.batches,rows=self.rows,
                    decoder_steps=self.steps,host_eos_checks=self.checks,tail_steps=self.tail,
                    row_steps=self.row_steps,valid_row_steps=self.useful,tail_row_steps=self.tail_rows)


def check_work(work, *, width, interval, requests, orders):
    """Validate the signed aggregate again when loading a selected profile."""
    full, remainder = divmod(requests,width)
    batches = (full+int(remainder>0))*orders
    n = requests*orders
    fields = {"interval","limit","batches","rows","decoder_steps","host_eos_checks","tail_steps",
              "row_steps","valid_row_steps","tail_row_steps"}
    require(isinstance(work,dict) and set(work)==fields
            and all(type(v) is int and v>=0 for v in work.values())
            and work["interval"]==interval and work["rows"]==n and work["batches"]==batches,
            "wrong greedy work identity")
    k, cap = interval,work["limit"]
    check_count = work["host_eos_checks"]
    steps,tail = work["decoder_steps"],work["tail_steps"]
    rows,extra,valid = work["row_steps"],work["tail_row_steps"],work["valid_row_steps"]
    require(k<=cap<=448 and batches<=steps<=cap*batches and tail<=min(steps-batches,(k-1)*batches)
            and check_count*k<=steps<=check_count*k+(cap%k)*batches
            and steps<=rows<=min(steps*width,cap*n)
            and (rows==steps*width if not remainder else rows<steps*width)
            and tail<=extra<=min(tail*width,(k-1)*n)
            and n<=valid<=rows-extra and (width>1 or valid==rows-extra),
            "impossible greedy work totals")


def check_online(evidence):
    """Reconcile a live FIFO's varying physical widths, excluding warmup."""
    plan = evidence["execution_plan"]
    k, cap = plan["eos_interval"], plan["max_tokens"]
    proof = evidence.get("decoder_work")
    widths = evidence["physical_widths"]
    width = plan.get("batch_size",1)
    require(type(k) is int and k in INTERVALS and type(cap) is int and k <= cap <= 448
            and type(width) is int and 1 <= width <= 20 and type(widths) is dict
            and all(key in map(str,range(1,width+1)) and type(n) is int and n > 0
                    for key,n in widths.items()), "invalid online decoder shape")
    batches = sum(widths.values())
    calls = sum(int(key)*n for key,n in widths.items())
    require(type(proof) is dict and set(proof)==set(DecoderWork(plan).summary())
            and all(type(n) is int and n >= 0 for n in proof.values())
            and proof["interval"] == k and proof["limit"] == cap and proof["batches"] == batches
            and type(evidence["calls"]) is int and proof["rows"] == calls == evidence["calls"],
            "wrong online decoder counters")
    steps, checks, tail = proof["decoder_steps"], proof["host_eos_checks"], proof["tail_steps"]
    rows, extra, valid = proof["row_steps"], proof["tail_row_steps"], proof["valid_row_steps"]
    require(batches <= steps <= cap*batches and tail <= min(steps-batches,(k-1)*batches)
            and checks*k <= steps <= checks*k+(cap%k)*batches
            and max(calls,steps) <= rows <= min(steps*width,cap*calls)
            and tail <= extra <= min(tail*width,(k-1)*calls) and calls <= valid <= rows-extra
            and (width>1 or (rows==steps and valid==rows-extra)),
            "impossible online decoder totals")
    if "decoder_trial" in plan:
        slots = evidence["fixed_decoder"]["slots"]
        require(set(widths) <= slots.keys()
                and rows == sum(int(key)*(slot["live"]["steps"]+slot["live"]["prefill_calls"])
                                for key,slot in slots.items())
                and steps == sum(slot["live"]["steps"]+slot["live"]["prefill_calls"]
                                 for slot in slots.values()), "online fixed decoder work disagrees")
