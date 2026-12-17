import sys,json,time
from concurrent.futures import ThreadPoolExecutor
from manifest import HERE
sys.path.insert(0,str(HERE.parent/"v21"))
from generate import batch
p=HERE/"qwen.jsonl"
done={json.loads(l)["index"] for l in p.read_text().splitlines()} if p.exists() else set()
labels=("RSUB","RDIV","RMOD","REJECT")
def generate(task):
    for _ in range(2):
        try: return batch(task)
        except (OSError,KeyError,ValueError): time.sleep(2)
start=time.monotonic()
with ThreadPoolExecutor(2) as ex,p.open("a",encoding="ascii",buffering=1) as f:
    for r in ex.map(generate,[(i,labels[i%4]) for i in range(240,264) if i not in done]):
        if r is not None:
            f.write(json.dumps(r)+"\n")
            print(r["index"],len(r["verified"]),round(time.monotonic()-start,1),flush=True)

