"""Evaluate the preserved V1 and V3.0 compilers on the V3.1 manifest."""
import ctypes as c
from collections import Counter
import hashlib,json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"v31"
sys.path.insert(0,str(ROOT/"experiment"))
from benchmark import Program,execute_program,run

def main():
    raw=(HERE/"manifest.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(HERE/"manifest.sha256").read_text().strip()
    rows=[json.loads(l) for l in raw.splitlines()]
    out={}
    for name in ("v1","v30"):
        path=ROOT/"tools-local"/(name+"-baseline.dll")
        sources=["core/compiler.c","core/bytecode.c","generated/model.c","reference/runtime.c"]
        if name=="v30":sources+=["-DNEURO_V3","v3/infer.c"]
        subprocess.run(["gcc","-Wall","-Wextra","-Werror","-O2","-shared","-Icore","-Igenerated",
                        *sources,"-o",str(path)],cwd=ROOT,check=True)
        cpu=c.CDLL(str(path))
        cpu.compile.restype=cpu.vm_run.restype=c.c_uint8
        result={}
        for row in rows:
            valid=bool(row["expected"][0])
            s=result.setdefault(row["split"]+("" if valid else "/invalid"),Counter())
            got=run(cpu,row["text"],row["bindings"])
            want=row["expected"]
            s.update(total=1,executed=got[0] is not None,exact=list(got)==want,
                     correct=valid and got[0] is not None and list(got[1:])==want[1:],
                     silent=got[2] is not None and list(got)!=want)
        out[name]=result
    (HERE/"baselines.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
if __name__=="__main__":main()
