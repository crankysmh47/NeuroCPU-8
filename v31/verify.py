"""Score actual portable firmware; reproduce the V3.0 attention ablations."""
from collections import Counter,defaultdict
import ctypes as c
import hashlib,json,os
import numpy as np
import torch
from bench import HERE,ROOT,load,oracle
from fit import legacy
from export import arrays,inference
from benchmark import Program,execute_program

def artifact_audit():
    checkpoint=ROOT/"v3/checkpoints"
    original=torch.load(checkpoint/"qat.pt",weights_only=True,map_location="cpu")
    p=arrays(original)
    order="ADD SUB RSUB MUL DIV MOD DOUBLE".split()
    from train import encode as original_encode
    scores={}
    for mode in ("original","uniform","disabled"):
        candidate=dict(p)
        if mode=="uniform": candidate["q"]=np.zeros_like(p["q"])
        if mode=="disabled": candidate["o"]=np.zeros_like(p["o"])
        scores[mode]=sum(order[int(np.argmax(inference(
            [i for i in original_encode(t,original["vocab"]) if i],candidate)[0]))]==label for t,label,_ in legacy())
    stale={}
    for stage in ("T4-336","T4-451","T5-336","T5-451"):
        path=checkpoint/(stage+".pt")
        cp=torch.load(path,weights_only=True,map_location="cpu")
        stale[stage]=dict(matching_tokenizer=cp["vocab"]==original["vocab"],
                          status="historical only",sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return dict(ablation=scores,historical_checkpoints=stale)

def compile_one(cpu,text,inputs):
    p,save,calls=Program(),c.c_bool(),c.c_uint32()
    status=cpu.compile(text.encode(),c.byref(p),c.byref(save),c.byref(calls))
    if status:return [None,status,None],calls.value
    status,value=execute_program(cpu,p,inputs)
    return [bytes(p.code[:p.length]).hex(),status,value],calls.value

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--ablation-only",action="store_true")
    args=parser.parse_args()
    result=artifact_audit()
    assert result["ablation"]==dict(original=19,uniform=13,disabled=4),result
    (HERE/"baseline-audit.json").write_text(json.dumps(result,indent=2)+"\n")
    if args.ablation_only:
        print(result)
        return
    cpu=c.CDLL(str(ROOT/"host/neuro.dll"))
    cpu.compile.restype=cpu.vm_run.restype=c.c_uint8
    all_results={}
    for r in load():
        panel=r["split"]+("/invalid" if r["label"]=="REJECT" else "")
        stats=all_results.setdefault(panel,dict(count=Counter(),families=defaultdict(Counter),examples=[]))
        expect=list(r["expected"])
        got,calls=compile_one(cpu,r["text"],r["bindings"])
        valid=expect[0] is not None
        exact=got==expect
        correct=valid and got[0] is not None and got[1:]==expect[1:]
        silent=got[2] is not None and not exact
        flags=dict(total=1,valid=valid,correct=correct,exact=exact,routed=bool(calls),
                   invalid_rejected=not valid and got[0] is None,silent=silent,
                   valid_rejected=valid and got[0] is None)
        for k,v in flags.items():
            stats["count"][k]+=v
            stats["families"][r["family"]][k]+=v
        if not exact and len(stats["examples"])<10:
            stats["examples"].append(dict(text=r["text"],got=got,expected=expect,calls=calls))
    for panel,row in all_results.items():
        row["macro_exact"]=float(np.mean([v["exact"]/v["total"] for v in row["families"].values()]))
        row["family_count"]=len(row.pop("families"))
        print(panel,row["count"],row["family_count"])
    dev=[]
    cases=[
      ("add 12 and 5 then triple the result","ADD",12,5,(("TRIPLE",0),),[]),
      ("please increase 12 by 5","ADD",12,5,(),[]),
      ("subtract 7 from 9 then halve the result","RSUB",7,9,(("HALF",0),),[]),
      ("5 plus 7 then triple the result","ADD",5,7,(("TRIPLE",0),),[]),
      ("19 reduced by 6","SUB",19,6,(),[]),
      ("increase 12 by 5","ADD",12,5,(),[]),("remove 5 from 12","RSUB",5,12,(),[]),
      ("find the product of 7 and 8","MUL",7,8,(),[]),("divide 3 into 12","RDIV",3,12,(),[]),
      ("double 12","DOUBLE",12,0,(),[]),("triple 12","TRIPLE",12,0,(),[]),("halve 12","HALF",12,0,(),[]),
      ("increase 12 by 5 then triple the result","ADD",12,5,(("TRIPLE",0),),[]),
      ("take 3 away from 10 then multiply the answer by 4","RSUB",3,10,(("MUL",4),),[]),
      ("make a program that finds the sum of two numbers","ADD",7,5,(),[7,5])]
    for text,lab,a,b,t,inputs in cases:
        got,calls=compile_one(cpu,text,inputs)
        exp=list(oracle(lab,a,b,t,bool(inputs)))
        dev.append(dict(text=text,got=got,expected=exp,calls=calls,passed=got==exp))
    report=dict(baseline=result,panels=all_results,development=dev)
    (HERE/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    assert all(d["passed"] for d in dev),dev
if __name__=="__main__":main()
