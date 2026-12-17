"""Distill the cached BERT-Tiny teacher only when it beats the student."""
import json
import torch
from torch.nn import functional as F
from fit import (HERE,ROOT,OUT,Model,grammar,encode,label,supervised,correct,
                 prepare_corpus,sha,metadata,load_checkpoint)

def main():
    torch.set_num_threads(2)
    data,stages,_,_=prepare_corpus()
    stats=json.loads((HERE/"training.json").read_text())["stages"]
    key=max((k for k in stats if k.startswith("T4-")),key=lambda k:(stats[k]["validation"],stats[k]["calibration"]))
    file=OUT/(key+".pt")
    cp=torch.load(file,map_location="cpu",weights_only=True)
    seed=cp["meta"]["seed"]
    expected=metadata(data,stages,cp["vocab"],key,cp["config"],seed,f"contrast-{seed}")
    load_checkpoint(file,expected,cp["vocab"])
    report=json.loads((HERE/"bert.json").read_text())
    teacher=max(report["epochs"],key=lambda row:(row["validation"],row["calibration"]))
    before=stats[key]
    if (teacher["validation"],teacher["calibration"]) <= (before["validation"],before["calibration"]):
        print("BERT teacher did not outrank",key)
        (HERE/"bert-distillation.json").write_text(json.dumps(dict(qualified=False,student=key,
          before=before,teacher=teacher),indent=2)+"\n")
        return
    source=torch.load(ROOT/"tools-local/bert-v31-logits.pt",weights_only=True,map_location="cpu")
    assert source["dataset"]==sha(data)
    torch.manual_seed(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    vocab=cp["vocab"]
    m=Model(len(vocab),*cp["config"]).to(device)
    m.load_state_dict(cp["state"])
    def pack(rows):
        items=[(encode(t,vocab),label(l)) for t,l in rows]
        indices=[i for i,r in enumerate(items) if r[0] is not None]
        x,y=zip(*(items[i] for i in indices))
        return torch.tensor(x,device=device),torch.tensor(y,device=device),indices
    x,y,ix=pack(data)
    soft=source["scores"][ix].to(device)
    keep=correct(soft,y)
    vx,vy,_=pack(grammar()["validation"])
    cx,cy,_=pack(grammar()["calibration"])
    opt=torch.optim.AdamW(m.parameters(),lr=.0008)
    for _ in range(2):
        for i in torch.randperm(len(y),device=device).split(128):
            opt.zero_grad()
            z=m(x[i])
            loss=supervised(z,y[i])
            for a,b in ((0,8),(8,10),(10,12)):
                mask=keep[i]
                if a<10:mask=mask & y[i,2].bool()
                if a==8:mask=mask & ((y[i,0]==1)|(y[i,0]==3)|(y[i,0]==4))
                if mask.any():
                    loss=loss+2*F.kl_div(F.log_softmax(z[mask,a:b]/2,dim=1),
                                         F.softmax(soft[i][mask,a:b]/2,dim=1),reduction="batchmean")
            loss.backward();opt.step()
    with torch.no_grad():
        after=dict(validation=int(correct(m(vx),vy).sum()),calibration=int(correct(m(cx),cy).sum()))
    row=dict(qualified=True,student=key,before=before,teacher=teacher,after=after,reliable_examples=int(keep.sum()))
    (HERE/"bert-distillation.json").write_text(json.dumps(row,indent=2)+"\n")
    cp["state"]=m.cpu().state_dict()
    cp["meta"]=metadata(data,stages,vocab,"bert-distilled",cp["config"],seed,key)
    torch.save(cp,OUT/"bert-distilled.pt")
    print(row)
if __name__=="__main__":main()
