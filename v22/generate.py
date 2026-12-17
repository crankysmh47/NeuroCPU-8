"""Supplement the inherited corpus using the existing loopback NInfer API."""
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v21"))
from generate import batch

LABELS=("RSUB","RDIV","RMOD","REJECT")
def main():
    dst=HERE/"qwen.jsonl"
    previous=[json.loads(line) for line in dst.read_text().splitlines()] if dst.exists() else []
    seen={r["index"] for r in previous}
    tasks=[(i,LABELS[i%4]) for i in range(160,240) if i not in seen]
    def retry(task):
        for _ in range(2):
            try: return batch(task)
            except (OSError,ValueError,KeyError) as exc: print(type(exc).__name__,flush=True)
        return None
    start=time.monotonic()
    verified={(r["label"],t) for r in previous for t in r["verified"]}
    with ThreadPoolExecutor(2) as workers,dst.open("a",encoding="ascii",buffering=1) as output:
        for row in workers.map(retry,tasks):
            if row is None: continue
            output.write(json.dumps(row)+"\n")
            verified.update((row["label"],t) for t in row["verified"])
            print(row["index"], row["label"],len(verified),round(time.monotonic()-start,1),flush=True)
if __name__=="__main__":
    main()

