"""Straight-through refinement against the integer model's exact forward logits."""
import copy
import torch
from train import OUT,Model,legacy,encode,label,supervised
from export import arrays,inference

def main():
    torch.set_num_threads(2)
    path=OUT/"qat.pt"
    cp=torch.load(path,weights_only=True,map_location="cpu")
    model=Model(len(cp["vocab"]),*cp["config"])
    model.load_state_dict(cp["state"])
    x=torch.tensor([encode(t,cp["vocab"]) for t,_,_ in legacy()])
    y=torch.tensor([label(l) for _,l,_ in legacy()])
    sequences=[[int(t) for t in row if t] for row in x]
    opt=torch.optim.AdamW(model.parameters(),lr=.0004)
    old=copy.deepcopy(cp)
    torch.save(old,OUT/"qat-fake.pt")
    for _ in range(24):
        opt.zero_grad()
        cp["state"]=model.state_dict()
        p=arrays(cp)
        integer=torch.tensor([inference(ids,p,raw_logits=True) for ids in sequences],dtype=torch.float32)/1024
        proxy=model(x,True)
        loss=supervised(proxy+(integer-proxy).detach(),y)
        loss.backward()
        opt.step()
    torch.save(cp,path)
    print("Exact-integer QAT forward, 24 steps, last loss",float(loss.detach()))
if __name__=="__main__": main()
