"""Data scaling, vocabulary ablation and validation/calibration-only selection."""
from collections import Counter
import ctypes as c
import json
import random
import re
import time

import numpy as np
import torch
from torch import nn

from data import HERE, PROGRAM_HEADS, components, normalize
from manifest import load
from benchmark import CLASSES, OPS, UNARY, Program, baseline, encode, execute_program, run
from fixed import Fixed
from gru import GRU, infer_float, load_rows

HARD_DENY=set("not never dont unless except or either neither instead without but absolute xor".split())

def prepare(text,vocab):
    text=" ".join(text.lower().split())
    if len(text)>95 or not re.fullmatch("[a-z0-9 -]+",text):
        return None,"tokenization"
    reusable=any(text.startswith(p+" ") for p in PROGRAM_HEADS)
    phrases=components(text)
    if not 1<=len(phrases)<=3:
        return None,"segments"
    parsed=[]
    for i,phrase in enumerate(phrases):
        words=phrase.split()
        if any(not re.fullmatch(r"[a-z]+|-?[0-9]+",w) for w in words):
            return None,"tokenization"
        nums=[int(w) for w in words if re.fullmatch(r"-?[0-9]+",w)]
        tokens=normalize(phrase).split()
        if not tokens or len(tokens)>20 or any(not -32768<=n<=32767 for n in nums):
            return None,"shape"
        if set(words)&HARD_DENY or "difference between" in phrase:
            return None,"denied"
        if (i==0 and len(nums)!=(0 if reusable else 2)) or (i>0 and len(nums)>1):
            return None,"arity"
        if i==0 and not reusable and abs(tokens.index("@a")-tokens.index("@b"))<2:
            return None,"adjacent"
        if any(w not in vocab for w in tokens):
            return None,"unknown"
        parsed.append((" ".join(tokens),nums))
    return (reusable,parsed),None

def logit_plan(rows,infer,vocab,lib,fallback=True):
    plan=[]
    inputs=[]
    blocks=Counter()
    for row in rows:
        if fallback:
            legacy=run(lib,row["text"],row["bindings"])
            if legacy[0] is not None:
                plan.append((legacy,None,None))
                blocks["v1_path"]+=1
                continue
        parsed,reason=prepare(row["text"],vocab)
        if not parsed:
            plan.append((None,None,None))
            blocks[("valid_" if row["labels"] else "invalid_")+reason]+=1
            continue
        reusable,clauses=parsed
        plan.append((None,parsed,len(inputs)))
        inputs.extend(text for text,_ in clauses)
    logits=infer(inputs) if inputs else np.empty((0,len(CLASSES)))
    assert logits.shape==(len(inputs),len(CLASSES))
    order=np.argsort(logits,axis=1)
    preds=order[:,-1]
    margins=(np.take_along_axis(logits,order[:,-2:],axis=1)[:,1]-
             np.take_along_axis(logits,order[:,-2:],axis=1)[:,0])
    return plan,preds,margins,blocks

def lower(labels,parsed,bindings,lib):
    reusable,clauses=parsed
    if labels[0] not in OPS:
        return None,1,None
    if reusable and len(bindings)!=2:
        bindings=[19,6]
    x,y=bindings if reusable else clauses[0][1]
    op=OPS[labels[0]]
    reverse=labels[0].startswith("R")
    if reverse:
        x,y=y,x
    emitted=[(1,0),(1,1),(32,int(reverse)),(op+16,int(not reverse))] if reusable else [(16,x),(op,y)]
    for label,(_,nums) in zip(labels[1:],clauses[1:]):
        if label in UNARY and not nums:
            emitted.append(UNARY[label])
        elif label in OPS and not label.startswith("R") and len(nums)==1:
            emitted.append((OPS[label],nums[0]))
        else:
            return None,1,None
    code=encode(emitted+[(48,0),(0,0)])
    payload=bytes.fromhex(code)
    p=Program((c.c_uint8*96).from_buffer_copy(payload.ljust(96,b"\0")),len(payload))
    if not lib.verify(c.byref(p)):
        return None,1,None
    status,value=execute_program(lib,p,bindings)
    return code,status,value

def evaluate(rows,prepared,lib,threshold=0,cache=None):
    plan,preds,margins,blocks=prepared
    total=Counter()
    groups={}
    label_total=Counter()
    label_correct=Counter()
    cache={} if cache is None else cache
    for i,(row,(legacy,parsed,start)) in enumerate(zip(rows,plan)):
        valid=bool(row["labels"])
        neural=legacy is None
        rejected=(None,1,None)
        if not neural:
            result=legacy
        elif parsed is None:
            result=rejected
        else:
            stop=start+len(parsed[1])
            labels=[CLASSES[i] for i in preds[start:stop]]
            label_total.update(row["labels"])
            label_correct.update(a for a,b in zip(row["labels"],labels) if a==b)
            cutoffs=([threshold]*len(labels) if isinstance(threshold,(int,float)) else
                     [threshold[label] for label in labels])
            if "REJECT" in labels or any(m<=cutoff for m,cutoff in zip(margins[start:stop],cutoffs)):
                result=rejected
            else:
                if i not in cache:
                    cache[i]=lower(labels,parsed,row["bindings"],lib)
                result=cache[i]
        raw,status,value=result
        exact=valid and raw==row["bytecode"]
        execution=valid and raw is not None and (status,value)==(row["status"],row["output"])
        silent=status==7 and not (exact and execution)
        critical=row.get("critical",False)
        counts=dict(valid=valid,invalid=not valid,accepted=raw is not None,exact=exact,
                    execution=execution,unsafe=not valid and raw is not None,
                    invalid_rejected=not valid and raw is None,valid_rejected=valid and raw is None,
                    silent=silent,critical_silent=critical and silent,critical=critical,
                    neural_exact=neural and exact,neural_execution=neural and execution,
                    legacy=not neural)
        total.update(counts)
        groups.setdefault(row["group"],Counter()).update(counts)
    return dict(total=dict(total),groups=groups,blocks=blocks,
                semantic_correct=label_correct,semantic_total=label_total)

def sampled(data,n,seed):
    rng=random.Random(seed)
    pool={label:[] for label in CLASSES}
    for r in data: pool[r[1]].append(r)
    for part in pool.values(): rng.shuffle(part)
    result=[]
    while len(result)<min(n,len(data)):
        for part in pool.values():
            if part and len(result)<n:
                result.append(part.pop())
    return result

def vocab_for(data,n):
    counts=Counter(w for t,_,_ in data for w in t.split())
    words=["<pad>","<unk>","@a","@b"]
    words.extend(w for w,_ in counts.most_common() if w not in words)
    return {w:i for i,w in enumerate(words[:n])}

def train_one(data,vocab,validation,lib,size,hidden,embedding,seed):
    torch.manual_seed(seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    from gru import encode_batch
    source,n=encode_batch([r[0] for r in data],vocab)
    x,n,y=[torch.as_tensor(t,device=device) for t in
           (source,n,[CLASSES.index(r[1]) for r in data])]
    model=GRU(len(vocab),embedding,hidden).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,24,eta_min=.0008)
    # Mild class weighting gives the rare roles signal without allowing
    # negatives or context-expanded common clauses to dominate training.
    count=torch.bincount(y,minlength=len(CLASSES)).clamp_min(1)
    weights=(count.float().mean()/count).sqrt().clamp(.55,2.5)
    name=f"{size}-{len(vocab)}-{embedding}-{hidden}-{seed}"
    best=None
    checkpoint=None
    best_epoch=0
    accepts=[]
    for epoch in range(24):
        model.train()
        for ids in torch.randperm(len(y),device=device).split(192):
            optimizer.zero_grad()
            loss=nn.functional.cross_entropy(model(x[ids],n[ids]),y[ids],weight=weights,label_smoothing=.015)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optimizer.step()
        schedule.step()
        model.eval()
        scores=logit_plan(validation,lambda t:infer_float(model,t,vocab),vocab,lib)
        verdict=evaluate(validation,scores,lib)["total"]
        key=(verdict["exact"]-verdict["unsafe"]-verdict["silent"],verdict["exact"])
        accepts.append(dict(epoch=epoch+1,loss=float(loss.detach().cpu()),**verdict))
        if best is None or key>best:
            best=key
            best_epoch=epoch+1
            checkpoint={k:v.cpu().clone() for k,v in model.state_dict().items()}
        if epoch+1-best_epoch>=7:
            break
    model.load_state_dict(checkpoint)
    model.cpu()
    return name,model,dict(config=[embedding,hidden],seed=seed,count=len(data),vocabulary=len(vocab),
                           parameters=sum(p.numel() for p in model.parameters()),
                           epoch=best_epoch,curve=accepts,vocab=vocab)

def operating_points(rows,plan,lib):
    thresholds=[0,256,512,1024,1536,2048,4096,6144,8192,12288,16384,32768,65536]
    results=[]
    cache={}
    for threshold in thresholds:
        results.append((threshold,evaluate(rows,plan,lib,threshold,cache)["total"]))
    def key(row):
        t,m=row
        passes=m["invalid_rejected"]>=.99*m["invalid"] and m["critical_silent"]==0
        return (passes,-m["critical_silent"],-m["unsafe"],-m["silent"],m["exact"],-t)
    scalar,scores=max(results,key=key)
    class_margins=dict.fromkeys(CLASSES,scalar)
    # Coordinate search on calibration only. Move a class margin only when
    # the full accepted bytecode improves the constrained objective.
    for label in CLASSES[:-1]:
        options=[]
        for threshold in thresholds:
            proposal={**class_margins,label:threshold}
            verdict=evaluate(rows,plan,lib,proposal,cache)["total"]
            options.append((key((threshold,verdict))[:-1],proposal,verdict))
        _,class_margins,scores=max(options,key=lambda z:z[0])
    return ((class_margins,scores) if len(set(class_margins.values()))>1 else (scalar,scores)),results

def raw_semantics(records,fp,integer):
    texts,expected=[],[]
    skipped=0
    for row in records:
        if not row["labels"]: continue
        phrases=components(row["text"])
        if len(phrases)!=len(row["labels"]):
            skipped+=1
            continue
        texts.extend(map(normalize,phrases))
        expected.extend(CLASSES.index(label) for label in row["labels"])
    y=np.array(expected)
    a,b=fp(texts).argmax(1),integer(texts).argmax(1)
    directional=0
    for target,predicted in zip(y,b):
        left,right=CLASSES[target],CLASSES[predicted]
        if left!=right and left in OPS and right in OPS and OPS[left]==OPS[right]:
            directional+=1
    return dict(clauses=len(y),float_correct=int((a==y).sum()),int8_correct=int((b==y).sum()),
                disagreements=int((a!=b).sum()),wrong_direction=directional,segments_skipped=skipped)

def main():
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    data=[json.loads(x) for x in (HERE/"training-forms.jsonl").read_text().splitlines()]
    rows=load()
    validation=[r for r in rows if r["split"]=="validation"]
    calibration=[r for r in rows if r["split"]=="calibration"]
    lib=baseline()
    cache=HERE/"models"
    cache.mkdir(exist_ok=True)
    specs=[(1000,192,12,32,336),(5000,192,12,32,336),(len(data),192,12,32,336),
           (len(data),98,12,32,336),(len(data),128,12,32,336),(len(data),256,12,32,336),
           (len(data),256,16,48,336),(len(data),256,12,32,917)]
    history={}
    candidates={}
    for size,limit,embedding,hidden,seed in specs:
        vocab=vocab_for(data,limit)
        name,model,info=train_one(sampled(data,size,336),vocab,validation,lib,size,hidden,embedding,seed)
        fx=Fixed(model)
        integer=lambda t:fx.infer(t,vocab)
        val=evaluate(validation,logit_plan(validation,integer,vocab,lib),lib)
        plan=logit_plan(calibration,integer,vocab,lib)
        (margin,cal),curve=operating_points(calibration,plan,lib)
        info.update(margin=margin,validation=val,calibration=cal,sweep=curve)
        history[name]=info
        key=(cal["invalid_rejected"]>=.99*cal["invalid"] and cal["critical_silent"]==0,
             cal["exact"],-cal["silent"],val["total"]["exact"],-info["parameters"])
        candidates[name]=key
        torch.save(dict(state=model.state_dict(),vocab=vocab,config=[embedding,hidden]),cache/(name+".pt"))
        (HERE/"training.json").write_text(json.dumps(history,indent=2)+"\n")
        print(name,"val exact",val["total"]["exact"],"cal",cal,"margin",margin,flush=True)
    name=max(candidates,key=candidates.get)
    chosen=history[name]
    cp=torch.load(cache/(name+".pt"),map_location="cpu",weights_only=True)
    model=GRU(len(cp["vocab"]),*cp["config"])
    model.load_state_dict(cp["state"])
    model.eval()
    vocab=cp["vocab"]
    float_infer=lambda t:infer_float(model,t,vocab)
    fx=Fixed(model)
    integer=lambda t:fx.infer(t,vocab)
    (HERE/"selected.json").write_text(json.dumps(dict(model=name,margin=chosen["margin"]),indent=2)+"\n")
    # The selected checkpoint and margin are written before scoring any final rows.
    final=[r for r in rows if r["split"]=="final"]
    old=[r for r in load_rows() if r["split"]=="test"]
    empty=lambda t:np.zeros((len(t),len(CLASSES)))
    from diagnose import load_v2
    v2=load_v2()
    result=dict(selected=name,margin_q12=chosen["margin"],neural_bytes=fx.export(HERE/"int8-model.json"),
                vocab_string_bytes=sum(len(w)+1 for w in vocab),seconds=time.monotonic()-start,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    for split,records in (("final",final),("v2_regression",old)):
        plans={"v1":(logit_plan(records,empty,vocab,lib),65536),
               "float_zero":(logit_plan(records,float_infer,vocab,lib),0),
               "int8_zero":(logit_plan(records,integer,vocab,lib),0),
               "int8_calibrated":(logit_plan(records,integer,vocab,lib),chosen["margin"]),
               "int8_neural_only":(logit_plan(records,integer,vocab,lib,False),chosen["margin"])}
        result[split]={k:evaluate(records,p,lib,t) for k,(p,t) in plans.items()}
        result[split]["v2_reference"]=v2(records,lib)
        result[split]["raw_semantics"]=raw_semantics(records,float_infer,integer)
        print(split,{k:v["total"] for k,v in result[split].items() if "total" in v},flush=True)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
