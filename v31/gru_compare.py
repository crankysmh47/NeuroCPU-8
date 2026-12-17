"""Evaluate the preserved V2.2 GRU operating point against the V3.1 manifest."""
import hashlib,json,sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"v22"))
from run import Evaluation,baseline,Fixed,fixed_scores,Model,Tokenizer

def main():
    torch.set_num_threads(2)
    raw=(HERE/"manifest.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(HERE/"manifest.sha256").read_text().strip()
    rows=[]
    for line in raw.splitlines():
        row=json.loads(line)
        b,s,v=row["expected"]
        rows.append({**row,"bytecode":b,"status":s,"output":v,
                     "labels":[row["label"]] if b else [],"group":row["category"]})
    folder=ROOT/"v22"
    selection=json.loads((folder/"chosen.json").read_text())["winner"]
    threshold=json.loads((folder/"selection.json").read_text())[selection]["threshold"]
    cp=torch.load(folder/"models"/(selection+".pt"),map_location="cpu",weights_only=True)
    kind,_,emb,hidden,factor,_=cp["config"]
    tokenizer=Tokenizer(kind,cp["tokens"])
    model=Model(len(tokenizer.tokens),emb,hidden,factor)
    model.load_state_dict(cp["state"])
    weights=Fixed(model)
    c=baseline()
    scores=lambda texts:fixed_scores(weights,tokenizer,factor,texts)
    result={}
    for split in ("validation","calibration","final","program-regression","challenge"):
        result[split]=Evaluation([r for r in rows if r["split"]==split],c,scores).score(threshold)
    (HERE/"gru-baseline.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v["total"] for k,v in result.items()})
if __name__=="__main__":main()
