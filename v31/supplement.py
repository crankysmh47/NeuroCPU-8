"""Run from the project root against the local NInfer instance. Cache raw rows outside Git."""
from qwen import job,ThreadPoolExecutor
from fit import HERE,ROOT,attest
import json,re
dst=ROOT/"tools-local"/"new.jsonl"
dst.parent.mkdir(exist_ok=True)
done={json.loads(x)['index']%3000 for x in dst.read_text().splitlines()} if dst.exists() else set()
with ThreadPoolExecutor(2) as pool,dst.open('a') as f:
    for r in pool.map(job,[i for i in range(128,176) if i not in done]):
        if r:print(json.dumps(r),file=f,flush=True)
prose=set()
commands=set()
for r in map(json.loads,dst.read_text().splitlines()):
    if r["kind"]=="prose":
        prose.update(r["verified"])
    else:
        for s in r["verified"]:
            t=re.sub(r"\bq\b","@b",re.sub(r"\bp\b","@a",s))
            if attest(t,r["label"]):commands.add((t,r["label"]))
(HERE/"supplement.json").write_text(json.dumps(dict(prose=sorted(prose),commands=sorted(commands)),indent=2)+"\n")
print(len(prose),len(commands))
