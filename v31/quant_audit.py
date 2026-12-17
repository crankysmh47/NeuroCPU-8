"""Individual float-to-integer decisions on held-out clauses and trusted forms."""
from collections import Counter
import json
import torch
from fit import HERE,OUT,Model,encode,grammar,label
from export import arrays,inference

def decision(z,threshold):
    op=max(range(8),key=lambda i:z[i])
    gap=z[op]-max(z[i] for i in range(8) if i!=op)
    difference=z[9]-z[8]
    if z[11]-z[10]<=threshold[0] or gap<=threshold[1]:return None
    if op in (1,3,4):
        if abs(difference)<=threshold[2]:return None
        return op,int(difference>0)
    return op,0

def main():
    cp=torch.load(OUT/"deploy.pt",weights_only=True,map_location="cpu")
    m=Model(len(cp["vocab"]),*cp["config"])
    m.load_state_dict(cp["state"]);m.eval()
    p=arrays(cp)
    cutoff=json.loads((HERE/"calibration.json").read_text())["threshold"]
    metrics={}
    for panel,rows in grammar().items():
        counts=Counter()
        examples=[]
        for text,name in rows:
            ids=encode(text,cp["vocab"])
            if not ids: continue
            want=label(name)[:2]
            with torch.inference_mode():
                fl=m(torch.tensor([ids]))[0].numpy()*1024
            q=inference([i for i in ids if i],p,True)
            before,after=decision(fl,cutoff),decision(q,cutoff)
            counts.update(total=1,float_correct=before==want,int_correct=after==want,
                          changes=before!=after,new_wrong=after is not None and after!=want and before in (None,want),
                          correct_to_reject=before==want and after is None,
                          direction_changes=before is not None and after is not None and before[0]==after[0] and before[1]!=after[1])
            if before!=after:examples.append(dict(text=text,float=before,integer=after,expected=want))
        metrics[panel]=dict(counts=counts,changes=examples)
    (HERE/"quant-audit.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print({k:v["counts"] for k,v in metrics.items()})
if __name__=="__main__":main()
