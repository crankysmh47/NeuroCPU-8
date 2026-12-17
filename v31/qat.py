"""Refine the deployed Q5 model with exact integer forward logits."""
import torch
from fit import OUT,Model,encode,label,supervised,prepare_corpus,metadata,load_checkpoint
from export import arrays,inference

def main():
    path=OUT/"deploy.pt"
    torch.set_num_threads(2)
    cp=torch.load(path,map_location="cpu",weights_only=True)
    data,stages,trusted,_=prepare_corpus()
    arch, vocab=cp["config"],cp["vocab"]
    seed,parent=cp["meta"]["seed"],cp["meta"]["parent"]
    old=metadata(data,stages,vocab,"deploy",arch,seed,parent,"q5-fake")
    # The code revision includes uncommitted changes by source SHA; revisions
    # are pinned when fitting, so do not run this across a source change.
    load_checkpoint(path,old,vocab)
    torch.save(cp,OUT/"deploy-fake.pt")
    rows=[(encode(t,vocab),label(l)) for t,l in trusted.items()]
    x=torch.tensor([tokens for tokens,_ in rows])
    y=torch.tensor([target for _,target in rows])
    ids=[[int(v) for v in row if v] for row in x]
    m=Model(len(vocab),*arch)
    m.load_state_dict(cp["state"])
    opt=torch.optim.AdamW(m.parameters(),lr=.0004)
    for _ in range(18):
        opt.zero_grad()
        cp["state"]=m.state_dict()
        params=arrays(cp)
        exact=torch.tensor([inference(t,params,True) for t in ids],dtype=torch.float32)/1024
        proxy=m(x,True)
        loss=supervised(proxy+(exact-proxy).detach(),y)
        loss.backward()
        opt.step()
    cp["meta"]=metadata(data,stages,vocab,"deploy",arch,seed,"deploy-fake","q5-exact-ste")
    torch.save(cp,path)
    print("V3.1 exact QAT, last loss",float(loss.detach()))
if __name__=="__main__":main()
