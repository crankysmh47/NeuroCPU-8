"""Local-only BERT-Tiny teacher comparison on the V3.1 validation families."""
import json,time
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer
from fit import HERE,grammar,prepare_corpus,label,supervised,correct,sha,ROOT

def main():
    model_id="google/bert_uncased_L-2_H-128_A-2"
    revision="30b0a37ccaaa32f332884b96992754e246e48c5f"
    start=time.monotonic()
    torch.manual_seed(336)
    torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    data,_,_,_=prepare_corpus()
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision,local_files_only=True)
    encoder=AutoModel.from_pretrained(model_id,revision=revision,local_files_only=True,use_safetensors=True).to(device)
    head=nn.Linear(encoder.config.hidden_size,12,bias=False).to(device)
    opt=torch.optim.AdamW(list(encoder.parameters())+list(head.parameters()),lr=.0003)
    def pack(data):
        return (tok([text for text,_ in data],return_tensors="pt",padding=True,
                    truncation=True,max_length=48).to(device),
                torch.tensor([label(l) for _,l in data],device=device))
    x,y=pack(data)
    vx,vy=pack(grammar()["validation"])
    cx,cy=pack(grammar()["calibration"])
    result=[]
    for _ in range(4):
        encoder.train()
        for i in torch.randperm(len(y),device=device).split(128):
            opt.zero_grad()
            z=head(encoder(**{k:v[i] for k,v in x.items()}).last_hidden_state[:,0])
            loss=supervised(z,y[i])
            loss.backward()
            opt.step()
        encoder.eval()
        with torch.inference_mode():
            result.append(dict(validation=int(correct(head(encoder(**vx).last_hidden_state[:,0]),vy).sum()),
                               calibration=int(correct(head(encoder(**cx).last_hidden_state[:,0]),cy).sum())))
    with torch.inference_mode():
        logits=torch.cat([head(encoder(**{k:v[i] for k,v in x.items()}).last_hidden_state[:,0]).cpu()
                          for i in torch.arange(len(y),device=device).split(128)])
    torch.save(dict(dataset=sha(data),scores=logits),ROOT/"tools-local/bert-v31-logits.pt")
    row=dict(model=model_id,revision=revision,device=device,epochs=result,
             validation_forms=len(vy),calibration_forms=len(cy),seconds=time.monotonic()-start)
    (HERE/"bert.json").write_text(json.dumps(row,indent=2)+"\n")
    print(row)
if __name__=="__main__":main()
