"""Grade the public English speech diagnostic. Emit counts, never audio or hypotheses."""
import json
from pathlib import Path
import sys


def score(source, rows, words, distance):
    refs=source["references"]
    if source["speech"]!="flite" or len(refs)!=4 or len(rows)!=len(refs):
        raise ValueError("wrong diagnostic size")
    errors=total=samples=0
    for i,(ref,row) in enumerate(zip(refs,rows,strict=True)):
        if not (row["request_id"]==ref["request_id"]==f"demo-{i}" and row["ok"] is True
                and row["eos"] is True and row["language"]=="en"
                and row["pcm_sha256"]==ref["pcm_sha256"] and row["samples"]==ref["samples"]):
            raise ValueError("wrong diagnostic recording or failed row")
        target,actual=words(ref["reference"]),words(row["text"])
        if not target or not actual:
            raise ValueError("empty diagnostic hypothesis or reference")
        total+=len(target)
        samples+=ref["samples"]
        errors+=distance(target,actual)
    # A coarse smoke limit for these fixed machine-generated utterances only.
    return dict(speech="flite",samples=samples,words=total,errors=errors,
                wer=errors/total,max_wer=0.20,passed=errors*5<=total)


if __name__=="__main__":
    from evaluation.wer import words,distance
    source=json.loads(Path(sys.argv[1]).read_bytes())
    rows=[json.loads(row) for row in Path(sys.argv[2]).read_bytes().splitlines()]
    print(json.dumps(score(source,rows,words,distance)))
