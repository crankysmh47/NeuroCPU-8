"""Research panel evaluation. The deployed dialect remains the V1 parser."""
import ctypes as c
from collections import Counter,defaultdict
import json
import numpy as np
import torch
from train import HERE,OUT,Model,encode,normalize,label,correct
from manifest import load
from export import arrays,inference
from benchmark import Program,baseline,encode as code,execute_program,run

OPCODES=(17,18,19,20,21)
def probe(cp,rows,lib,cut,integer=False):
    params=arrays(cp) if integer else None
    model=Model(len(cp["vocab"]),*cp["config"])
    model.load_state_dict(cp["state"]);model.eval()
    records=[]
    for row in rows:
        ids=encode(normalize(row["text"]),cp["vocab"])
        actual=(None,1,None)
        raw=None
        if ids:
            with torch.no_grad():
                raw=np.array(inference([i for i in ids if i],params,True))/1024 if integer else model(torch.tensor([ids]))[0].numpy()
            op=int(raw[:8].argmax());reverse=int(raw[9]>raw[8])
            margin=float(raw[11]-raw[10])
            import re
            numbers=[int(x) for x in re.findall(r"(?<![a-z])-?[0-9]+",row["text"])]
            if op<len(OPCODES) and len(numbers)==2 and margin>cut:
                if op in (1,3,4) and reverse: numbers.reverse()
                bytecode=code([(16,numbers[0]),(OPCODES[op],numbers[1]),(48,0),(0,0)])
                b=bytes.fromhex(bytecode)
                p=Program((c.c_uint8*96).from_buffer_copy(b.ljust(96,b"\0")),len(b))
                if lib.verify(c.byref(p)):
                    status,result=execute_program(lib,p,())
                    actual=(bytecode,status,result)
        records.append((row,actual,raw))
    return records

def metrics(records,has_tokens=True):
    n=Counter()
    fam=defaultdict(Counter)
    examples=[]
    for row,(code,status,val),raw in records:
        valid=bool(row["labels"])
        correct=valid and code is not None and (status,val)==(row["status"],row["output"])
        exact=valid and code==row["bytecode"]
        silent=status==7 and not exact
        values=dict(valid=valid,invalid=not valid,correct=correct,exact=exact,silent=silent,
                    invalid_rejected=not valid and code is None,valid_rejected=valid and code is None,
                    length_rejected=has_tokens and raw is None)
        if raw is not None and valid:
            op,d,_=label(row["labels"][0])
            values["operation_correct"]=raw[:8].argmax()==op
            if op in (1,3,4):
                values["direction_total"]=1
                values["direction_joint_correct"]=raw[:8].argmax()==op and raw[8:10].argmax()==d
        for k,v in values.items():
            n[k]+=int(v)
            fam[row["family"]][k]+=int(v)
        if silent and len(examples)<3: examples.append([row["text"],row["output"],val])
    return dict(total=n,macro=float(np.mean([f["correct"]/f["valid"] for f in fam.values() if f["valid"]])),
                families=len(fam),silent_examples=examples)

def main():
    torch.set_num_threads(2)
    lib=baseline()
    sets={split:[r for r in load() if r["split"]==split] for split in ("validation","calibration","bounded","challenge")}
    results={}
    selected=json.loads((HERE/"training.json").read_text())["selected"]
    for name in (selected,"v1-specialized","qat"):
        cp=torch.load(OUT/(name+".pt"),weights_only=True,map_location="cpu")
        integer=name=="qat"
        curves=[(cut,metrics(probe(cp,sets["calibration"],lib,cut,integer))) for cut in (0,.25,.5,1,2,4)]
        cut=max(curves,key=lambda pair:(pair[1]["total"]["exact"]-2*pair[1]["total"]["silent"],pair[1]["total"]["exact"]))[0]
        results[name]=dict(calibration=curves,threshold=cut)
        for panel in ("bounded","challenge"):
            cases=probe(cp,sets[panel],lib,cut,integer)
            results[name][panel]=metrics(cases)
            if integer:
                floating=probe(cp,sets[panel],lib,cut)
                results[name][panel]["float_comparison"]=dict(
                    metrics=metrics(floating),
                    bytecode_changes=sum(a[1][0]!=b[1][0] for a,b in zip(cases,floating)),
                    outcome_changes=sum(a[1][1:]!=b[1][1:] for a,b in zip(cases,floating)))
    results["V1"]={panel:metrics([(r,run(lib,r["text"],r["bindings"]),None) for r in sets[panel]],False)
                   for panel in ("bounded","challenge")}
    from gru import GRU, Candidate
    from fixed import Fixed
    g=torch.load(HERE.parent/"experiment/checkpoints/12x32.pt",map_location="cpu",weights_only=True)
    gru=GRU(len(g["vocab"]),*g["config"])
    gru.load_state_dict(g["state"])
    ref=Fixed(gru)
    results["V2_GRU"]={}
    for panel in ("bounded","challenge"):
        base=Candidate(lambda texts:ref.infer(texts,g["vocab"]),g["vocab"],lib,16384)
        predicted=base.execute_batch(sets[panel])
        results["V2_GRU"][panel]=metrics([(r,a,None) for r,a in zip(sets[panel],predicted)],False)
    results["validation_direction"]={}
    for name in (f"T{i}-{seed}" for i in (1,2,3) for seed in (336,451,922)):
        cp=torch.load(OUT/(name+".pt"),weights_only=True,map_location="cpu")
        result=metrics(probe(cp,sets["validation"],lib,0))["total"]
        results["validation_direction"][name]=[result["direction_joint_correct"],result["direction_total"]]
    (HERE/"evaluation.json").write_text(json.dumps(results,indent=2)+"\n")
    print({n:{p:v[p]["total"] for p in ("bounded","challenge")} for n,v in results.items() if "bounded" in v})
if __name__=="__main__": main()
