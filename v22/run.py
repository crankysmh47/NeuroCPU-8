"""Fit compact recurrent models and score the frozen benchmark once."""
from collections import Counter,defaultdict
import json
import random
import re
import time

import numpy as np
import torch
from torch import nn

from bench import HERE, read
from benchmark import CLASSES, OPS, baseline, run
from data import components, normalize, PROGRAM_HEADS
from fixed import Fixed
from representation import (Model, Tokenizer, fit_tokenizer, infer_float, fixed_scores,
                            OP_INDEX, DIRECTION, BRANCH, costs)
from train import lower

DENY=set("not never dont unless except or either neither instead without but absolute xor reciprocal average logarithm square squared".split())
BANNED=("difference between","greatest common divisor","power of","to the power",
        "until there","only when","both the value and","rotate the bits","pretend you know")
BOUND=(0,256,512,1024,1536,2048,3072,4096,6144,8192,12288,16384,32768)
CONFIGS=(
    ("word",128,12,32,False,922),("word",192,12,32,False,922),
    ("word",256,12,32,False,922),("word",384,12,32,False,922),
    ("word",512,12,32,False,922),("char",31,4,24,False,922),
    ("char",31,8,32,False,922),("char",31,12,48,False,922),
    ("subword",64,12,32,False,922),("subword",96,12,32,False,922),
    ("subword",128,12,32,False,922),("subword",192,12,32,False,922),
    ("subword",256,12,32,False,922),("subword",128,12,32,True,922),
)

def prepare(text):
    text=" ".join(text.lower().split())
    if len(text)>95 or not re.fullmatch(r"[a-z0-9 -]+",text):
        return None,"tokenization"
    if any(phrase in text for phrase in BANNED) or DENY.intersection(text.split()):
        return None,"unsupported_or_negation"
    reusable=any(text.startswith(p+" ") for p in PROGRAM_HEADS)
    phrases=components(text)
    if not 1<=len(phrases)<=3:
        return None,"segmentation"
    clauses=[]
    for i,phrase in enumerate(phrases):
        words=phrase.split()
        if not words or any(not re.fullmatch(r"[a-z]+|-?[0-9]+",w) for w in words):
            return None,"tokenization"
        nums=[int(w) for w in words if re.fullmatch(r"-?[0-9]+",w)]
        if any(not -32768<=n<=32767 for n in nums):
            return None,"literal_range"
        if (i==0 and len(nums)!=(0 if reusable else 2)) or (i and len(nums)>1):
            return None,"arity"
        t=normalize(phrase)
        if i==0 and not reusable and "@a @b" in t:
            return None,"adjacent_operands"
        if not nums and i==0 and reusable and not re.search(r"\b(inputs?|values?|numbers?|operands?|quantities)\b",t):
            return None,"program_arguments"
        clauses.append((t,nums))
    return (reusable,clauses),None

class Evaluation:
    def __init__(self,rows,lib,infer,fallback=True):
        self.rows=rows
        self.lib=lib
        self.plan=[]
        phrases=[]
        for row in rows:
            legacy=run(lib,row["text"],row["bindings"]) if fallback else (None,1,None)
            if legacy[0] is not None:
                self.plan.append((legacy,None,0,"v1"))
                continue
            parsed,reason=prepare(row["text"])
            self.plan.append((None,parsed,len(phrases),reason))
            if parsed:
                phrases.extend(t for t,_ in parsed[1])
        self.phrases=phrases
        logits=infer(phrases) if phrases else np.empty((0,len(CLASSES)))
        order=np.argsort(logits,axis=1)[:,-2:]
        self.pred=order[:,1]
        self.margin=np.diff(np.take_along_axis(logits,order,axis=1),axis=1).ravel()
        self.cache={}

    def score(self,threshold=0,known=None,details=False):
        total=Counter()
        groups=defaultdict(Counter)
        lexical=defaultdict(Counter)
        families=defaultdict(Counter)
        blocks=Counter()
        examples=defaultdict(list)
        decisions=[]
        raw_counts=Counter()
        for i,(r,(legacy,parsed,start,reason)) in enumerate(zip(self.rows,self.plan)):
            valid=bool(r["bytecode"])
            result=(None,1,None)
            if legacy:
                result=legacy
            elif parsed:
                end=start+len(parsed[1])
                labels=[CLASSES[j] for j in self.pred[start:end]]
                for a,b in zip(r["labels"],labels):
                    raw_counts["clauses"]+=1
                    raw_counts["semantic_correct"]+=a==b
                    normal=lambda op:op[1:] if op in ("RSUB","RDIV","RMOD") else op
                    raw_counts["operation_correct"]+=normal(a)==normal(b)
                    raw_counts["noncommutative"]+=normal(a) in ("SUB","DIV","MOD")
                    raw_counts["direction_joint_correct"]+=normal(a) in ("SUB","DIV","MOD") and a==b
                    raw_counts["direction_only_error"]+=normal(a)==normal(b) and a!=b
                cuts=[threshold.get(l,0) for l in labels] if isinstance(threshold,dict) else [threshold]*len(labels)
                if "REJECT" in labels:
                    reason="model_reject"
                elif any(a<=b for a,b in zip(self.margin[start:end],cuts)):
                    reason="margin"
                else:
                    if i not in self.cache:
                        self.cache[i]=lower(labels,parsed,r["bindings"],self.lib)
                    result=self.cache[i]
                    if result[0] is None:
                        reason="class_or_bytecode_shape"
            raw,status,value=result
            exact=valid and raw==r["bytecode"]
            execution=valid and raw is not None and (status,value)==(r["status"],r["output"])
            silent=status==7 and not (exact and execution)
            unsafe=not valid and raw is not None
            counted=dict(valid=valid,invalid=not valid,accepted=raw is not None,exact=exact,
                         correct=execution,silent=silent,unsafe=unsafe,invalid_rejected=not valid and raw is None,
                         critical=bool(r.get("critical")),critical_silent=bool(r.get("critical")) and silent,
                         neural_correct=legacy is None and execution,legacy=legacy is not None,
                         valid_reached=valid and bool(parsed),valid_rejected=valid and raw is None)
            total.update(counted)
            groups[r["group"]].update(counted)
            families[r["family"]].update(counted)
            if known is not None:
                surface={w for clause in components(r["text"]) for w in normalize(clause).split()}
                lexical["known" if surface<=known else "unseen"].update(counted)
            if reason:
                blocks[("valid_" if valid else "invalid_")+reason]+=1
            s="correct" if exact and execution else "silent" if silent else "rejected" if raw is None else "other"
            decisions.append(s)
            if details and len(examples[s])<8:
                examples[s].append([r["text"],r["output"],value,status,r["group"]])
        valid_f=[f for f in families.values() if f["valid"]]
        invalid_f=[f for f in families.values() if f["invalid"]]
        out=dict(total=dict(total),groups=dict(groups),lexical=dict(lexical),blocks=dict(blocks),
                 semantic=dict(raw_counts),families=len(valid_f),invalid_families=len(invalid_f),
                 macro=float(np.mean([f["correct"]/f["valid"] for f in valid_f])) if valid_f else 0,
                 macro_invalid_rejection=float(np.mean([f["invalid_rejected"]/f["invalid"] for f in invalid_f])) if invalid_f else 0)
        if details:
            out.update(examples=dict(examples),decisions=decisions)
        return out

def unknown_rate(rows,tokenizer):
    phrases=[normalize(part) for r in rows if r["labels"] for part in components(r["text"])]
    return dict(total=len(phrases),with_unknown=sum(1 in tokenizer.encode(t) for t in phrases))

def merit(metric):
    t=metric["total"]
    if (t["invalid_rejected"]>=.99*t["invalid"] and not t["critical_silent"] and
            t["exact"]>=.8*t["valid"]):
        return 1,t["exact"],-t["silent"]
    return 0,t["exact"]-2*t["unsafe"]-2*t["silent"],t["exact"]

def fit(config,data,vrows,crows,lib):
    kind,size,emb,hidden,factor,seed=config
    tokenizer=fit_tokenizer(data,kind,size)
    torch.manual_seed(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=Model(len(tokenizer.tokens),emb,hidden,factor).to(device)
    x,n=tokenizer.batch([t for t,_,_ in data])
    labels=np.asarray([CLASSES.index(l) for _,l,_ in data])
    x,n,y=map(lambda t:torch.as_tensor(t,device=device),(x,n,labels))
    op=torch.as_tensor(OP_INDEX,device=device)[y]
    direction=torch.as_tensor(DIRECTION,device=device)[y]
    branch=torch.as_tensor(BRANCH,device=device)[y]
    count=torch.bincount(y,minlength=len(CLASSES)).clamp_min(1).float()
    weights=(count.mean()/count).sqrt().clamp(.5,3)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,22,eta_min=.001)
    curve=[]
    best=None
    epoch_best=0
    for epoch in range(22):
        model.train()
        for ids in torch.randperm(len(y),device=device).split(192):
            optimizer.zero_grad()
            source=x[ids]
            if kind=="word":
                source=torch.where((source>=4)&(torch.rand_like(source,dtype=torch.float32)<.055),
                                   torch.ones_like(source),source)
            scores=model(source,n[ids])
            if factor:
                op_loss=nn.functional.cross_entropy(scores[:,:9],op[ids],reduction="none",label_smoothing=.015)
                dir_loss=nn.functional.cross_entropy(scores[:,9:],direction[ids],reduction="none")
                loss=((op_loss+dir_loss*branch[ids])*weights[y[ids]]).mean()
            else:
                loss=nn.functional.cross_entropy(scores,y[ids],weight=weights,label_smoothing=.015)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step()
        schedule.step()
        model.eval()
        verdict=Evaluation(vrows,lib,lambda t:infer_float(model,tokenizer,t)).score()
        key=merit(verdict)
        curve.append([epoch+1,float(loss.detach().cpu()),verdict["total"]])
        if best is None or key>best:
            best=key
            epoch_best=epoch+1
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch+1-epoch_best>=6: break
    model.load_state_dict(state)
    model.cpu()
    fixed=Fixed(model)
    infer=lambda t:fixed_scores(fixed,tokenizer,factor,t)
    val=Evaluation(vrows,lib,infer).score()
    cal=Evaluation(crows,lib,infer)
    curve_cal=[(m,cal.score(m)) for m in BOUND]
    margin,calibrated=max(curve_cal,key=lambda p:merit(p[1]))
    # Coordinate one pass on calibration only; require an improvement.
    per_class=dict.fromkeys(CLASSES,margin)
    for label in CLASSES[:-1]:
        for threshold in BOUND:
            option={**per_class,label:threshold}
            m=cal.score(option)
            if merit(m)>merit(calibrated):
                per_class,calibrated=option,m
    return model,tokenizer,dict(config=config,curve=curve,val=val,cal=calibrated,epoch=epoch_best,
                                threshold=per_class,global_curve=[(m,d["total"]) for m,d in curve_cal],
                                unknown_validation=unknown_rate(vrows,tokenizer))

def name(config):
    return "-".join(map(str,config))

def main():
    began=time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    data=[json.loads(x) for x in (HERE/"training.jsonl").read_text().splitlines()]
    records=read()
    vrows=[r for r in records if r["split"]=="validation"]
    crows=[r for r in records if r["split"]=="calibration"]
    lib=baseline()
    destination=HERE/"models"
    destination.mkdir(exist_ok=True)
    scores_file=HERE/"selection.json"
    history=json.loads(scores_file.read_text()) if scores_file.exists() else {}
    def execute(config):
        key=name(config)
        if key in history and (destination/(key+".pt")).exists():
            return
        model,tokenizer,meta=fit(config,data,vrows,crows,lib)
        history[key]=meta
        torch.save(dict(config=config,tokens=tokenizer.tokens,state=model.state_dict()),destination/(key+".pt"))
        scores_file.write_text(json.dumps(history,indent=2)+"\n")
        print(key,"val",meta["val"]["total"],"cal",meta["cal"]["total"],flush=True)
    for config in CONFIGS:
        execute(config)
    def rank(item):
        return merit(item[1]["cal"]),merit(item[1]["val"])
    leading=max(history.items(),key=rank)[1]["config"]
    execute(tuple(leading[:-1])+(1451,))
    finalists={kind:max(((key,m) for key,m in history.items() if m["config"][0]==kind),key=rank)[0]
               for kind in ("word","char","subword")}
    winner=max(history.items(),key=rank)[0]
    chosen=dict(finalists=finalists,winner=winner)
    (HERE/"chosen.json").write_text(json.dumps(chosen,indent=2)+"\n")
    final=[r for r in records if r["split"]=="final"]
    unigrams={w for t,_,_ in data for w in t.split()}
    results=dict(chosen=chosen,device=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    empty=lambda t:np.zeros((len(t),12))
    results["v1"]=Evaluation(final,lib,empty).score(known=unigrams)
    # Explicit old-system comparison on the same new final manifest.
    from diagnose import load_v2
    results["v2"]=load_v2()(final,lib)
    from train import logit_plan, evaluate
    v21_checkpoint=HERE.parent/"v21/models/15471-256-12-32-336.pt"
    cp=torch.load(v21_checkpoint,map_location="cpu",weights_only=True)
    from gru import GRU
    old=GRU(len(cp["vocab"]),*cp["config"])
    old.load_state_dict(cp["state"])
    old_fx=Fixed(old)
    v21_margin=json.loads((HERE.parent/"v21/selected.json").read_text())["margin"]
    # V2.1's calibration uses class-specific thresholds. Run its actual bytecode path.
    from train import lower as old_lower
    old_plan,old_preds,old_margins,old_blocks=logit_plan(final,lambda t:old_fx.infer(t,cp["vocab"]),cp["vocab"],lib)
    from benchmark import report
    predicted=[]
    for r,(legacy,prepared,offset) in zip(final,old_plan):
        result=legacy or (None,1,None)
        if prepared:
            stop=offset+len(prepared[1])
            labels=[CLASSES[k] for k in old_preds[offset:stop]]
            if "REJECT" not in labels and all(m>v21_margin[l] for m,l in zip(old_margins[offset:stop],labels)):
                result=old_lower(labels,prepared,r["bindings"],lib)
        predicted.append(result)
    iterator=iter(predicted)
    results["v21"]=dict(metrics=report(final,lambda _:next(iterator)),blocks=old_blocks)
    for kind,key in finalists.items():
        saved=torch.load(destination/(key+".pt"),map_location="cpu",weights_only=True)
        _,size,emb,hidden,factor,_=saved["config"]
        tokenizer=Tokenizer(kind,saved["tokens"])
        model=Model(len(tokenizer.tokens),emb,hidden,factor)
        model.load_state_dict(saved["state"])
        model.eval()
        fx=Fixed(model)
        f=Evaluation(final,lib,lambda t:infer_float(model,tokenizer,t))
        q=Evaluation(final,lib,lambda t:fixed_scores(fx,tokenizer,factor,t))
        threshold=history[key]["threshold"]
        floating=f.score({l:t/4096 for l,t in threshold.items()},known=unigrams,details=True)
        integer=q.score(threshold,known=unigrams,details=True)
        zero=q.score(0,known=unigrams)
        changes=Counter(a+"->"+b for a,b in zip(floating.pop("decisions"),integer.pop("decisions")) if a!=b)
        result=dict(model=key,float=floating,int8=integer,int8_zero=zero,transition=dict(changes),
                    prediction_changes=int(np.count_nonzero(f.pred!=q.pred)),
                    int8_direction_changes=sum(BRANCH[a] and BRANCH[b] and OP_INDEX[a]==OP_INDEX[b] and
                                               DIRECTION[a]!=DIRECTION[b] for a,b in zip(f.pred,q.pred)),
                    margin_mean_abs_q12=float(np.mean(np.abs(f.margin*4096-q.margin))),
                    unknown=unknown_rate(final,tokenizer),costs=costs(model,tokenizer,q.phrases))
        if key==winner:
            result["neural_only"]=Evaluation(final,lib,lambda t:fixed_scores(fx,tokenizer,factor,t),
                                             fallback=False).score(threshold,known=unigrams)
            fx.export(HERE/"int8-model.json")
            old_rows=[]
            from manifest import load
            old_rows.extend(r for r in load() if r["split"]=="final")
            result["exposed_v21"]=Evaluation(old_rows,lib,lambda t:fixed_scores(fx,tokenizer,factor,t)).score(threshold)
        results[kind]=result
        print("FINAL",kind,integer["total"],"macro",integer["macro"],flush=True)
    results["seconds"]=round(time.monotonic()-began,2)
    (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
