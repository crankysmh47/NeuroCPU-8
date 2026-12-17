"""Optional local fine-tuning of Google's public BERT-Tiny weights."""
import json, time
import torch
from torch import nn
from huggingface_hub import snapshot_download
from transformers import AutoModel,AutoTokenizer
from train import HERE,OUT,Model,encode,corpus,load,normalize,label,supervised,correct
from torch.nn import functional as F

def main():
    start=time.monotonic()
    model_id="google/bert_uncased_L-2_H-128_A-2"
    rev="30b0a37ccaaa32f332884b96992754e246e48c5f"
    path=snapshot_download(model_id,revision=rev,allow_patterns=["*.json","vocab.txt","model.safetensors"])
    torch.manual_seed(336)
    torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    enc=AutoModel.from_pretrained(path,local_files_only=True,use_safetensors=True).to(device)
    head=nn.Linear(enc.config.hidden_size,12,bias=False).to(device)
    opt=torch.optim.AdamW(list(enc.parameters())+list(head.parameters()),lr=.0003)
    data=corpus()
    val=[r for r in load() if r["split"]=="validation"]
    def batch(texts):
        return tok(texts,max_length=48,padding=True,truncation=True,return_tensors="pt").to(device)
    a=batch([t for t,_ in data])
    y=torch.tensor([label(o) for _,o in data],device=device)
    b=batch([normalize(r["text"]) for r in val])
    z=torch.tensor([label(r["labels"][0] if r["labels"] else "REJECT") for r in val],device=device)
    curve=[]
    for _ in range(3):
        enc.train()
        for i in torch.randperm(len(data),device=device).split(128):
            opt.zero_grad()
            s=head(enc(**{k:v[i] for k,v in a.items()}).last_hidden_state[:,0])
            loss=supervised(s,y[i])
            loss.backward()
            opt.step()
        enc.eval()
        with torch.inference_mode():
            pred=head(enc(**b).last_hidden_state[:,0])
            curve.append(int(correct(pred,z).sum()))
    cp=torch.load(OUT/"T3-451.pt",map_location="cpu",weights_only=True)
    student=Model(len(cp["vocab"]),*cp["config"])
    student.load_state_dict(cp["state"])
    student.to(device)
    keep=[i for i,(t,_) in enumerate(data) if encode(t,cp["vocab"]) is not None]
    x=torch.tensor([encode(data[i][0],cp["vocab"]) for i in keep],device=device)
    idx=torch.tensor(keep,device=device)
    sy=y[idx]
    vrows=[r for r in val if encode(normalize(r["text"]),cp["vocab"])]
    vx=torch.tensor([encode(normalize(r["text"]),cp["vocab"]) for r in vrows],device=device)
    vy=torch.tensor([label(r["labels"][0] if r["labels"] else "REJECT") for r in vrows],device=device)
    with torch.no_grad():
        before=int(correct(student(vx),vy).sum())
        soft=torch.cat([head(enc(**{k:v[j] for k,v in a.items()}).last_hidden_state[:,0])
                        for j in idx.split(128)])
        reliable=correct(soft,sy)
    so=torch.optim.AdamW(student.parameters(),lr=.0008)
    for _ in range(2):
        for i in torch.randperm(len(x),device=device).split(128):
            so.zero_grad()
            p=student(x[i])
            loss=supervised(p,sy[i])
            truth=sy[i]
            for col in (slice(0,8),slice(8,10),slice(10,12)):
                use=reliable[i]
                if col.start<10: use=use & truth[:,2].bool()
                if col.start==8: use=use & ((truth[:,0]==1)|(truth[:,0]==3)|(truth[:,0]==4))
                if use.any():
                    loss=loss+2*F.kl_div(F.log_softmax(p[use,col]/2,dim=-1),F.softmax(soft[i][use,col]/2,dim=-1),
                                           reduction="batchmean")
            loss.backward()
            so.step()
    with torch.no_grad():
        after=int(correct(student(vx),vy).sum())
    torch.save({**cp,"state":student.cpu().state_dict()},OUT/"bert-distilled.pt")
    report=dict(distillation=dict(source="T3-451",before=before,after=after,total=len(vy)),model=model_id,revision=rev,parameters=sum(t.numel() for t in enc.parameters())+
                sum(t.numel() for t in head.parameters()),curve=curve,total=len(z),seconds=time.monotonic()-start)
    (HERE/"bert.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
if __name__=="__main__": main()
