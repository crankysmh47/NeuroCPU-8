"""Curriculum, reproducible checkpoint identities and matched width/depth screens."""
import hashlib,json,math,re,sys,time,subprocess
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from bench import HERE,ROOT,LANG,load,render,OPS,UNARY
sys.path.insert(0,str(ROOT/"v3"))
from train import Model,legacy,label,supervised,correct,normalize,skeleton,components,attest

OUT=HERE/"checkpoints"
POS=24
ARCH=((16,32,1),(24,48,1),(16,32,2),(24,48,2),(32,64,1))
def sha(blob):
    return hashlib.sha256(blob if isinstance(blob,bytes) else json.dumps(blob,sort_keys=True).encode()).hexdigest()

def mapped(text):
    return " ".join("@a" if w=="x" else "@b" if w=="y" else w for w in text.split())
def grammar():
    return {partition:[(mapped(s),label_) for label_,forms in LANG[partition].items() for s in forms]
            for partition in ("development","validation","calibration","final","program","continuations")}
def classes(text,tag):
    return (text,list(label(tag)))

def prepare_corpus():
    original=[json.loads(l) for l in (ROOT/"v22/training.jsonl").read_text().splitlines()]
    old=grammar()
    held={skeleton(s) for p in ("validation","calibration","final") for s,_ in old[p]}
    for r in load():
        if r["split"] in ("final","validation","calibration","challenge"):
            held.update(skeleton(s) for s in components(r["text"]))
    from difflib import SequenceMatcher
    held_lengths=defaultdict(list)
    for x in held:held_lengths[len(x)].append(x)
    seen={}
    def allowed(s):
        k=skeleton(s)
        if k not in seen:
            seen[k]=k not in held and not any(len(k)>=6 and SequenceMatcher(None,k,x,autojunk=False).ratio()>=.90
                    for n in range(len(k)-1,len(k)+2) for x in held_lengths[n])
        return seen[k]
    raw_file=HERE/"qwen.jsonl"
    qwen=list(map(json.loads,raw_file.read_text().splitlines())) if raw_file.exists() else []
    direct=set()
    stages=defaultdict(set)
    rows={}
    collisions=set()
    def store(t,tag):
        if t in rows and rows[t]!=tag: collisions.add(t)
        rows[t]=tag
    for t,tag,source in original:
        if not allowed(t) or not attest(t,tag):continue
        store(t,tag)
        stages["instructions"].add(t)
    for r in qwen:
        if r["kind"]=="prose":
            for s in r["verified"]:
                if allowed(s):
                    direct.add(s)
                    topic=r["topic"]
                    stage=("terminology" if ("definition" in topic or "synonyms" in topic or "identity" in topic) else "grammar")
                    stages[stage].add(s)
        else:
            for s in r["verified"]:
                t=re.sub(r"\bq\b","@b",re.sub(r"\bp\b","@a",s))
                if allowed(t) and attest(t,r["label"]):
                    direct.add(t)
                    store(t,r["label"])
                    stages["instructions"].add(t)
    defs=[
        ("sum","addition","both operands contribute to the total"),
        ("difference","subtraction","the subtrahend is removed from the minuend"),
        ("product","multiplication","the two factors are multiplied"),
        ("quotient","integer division","the dividend is divided by the divisor"),
        ("remainder","integer division","part of the dividend remains after division"),
        ("divisor","division","the divisor is the number that divides the dividend"),
        ("dividend","division","the dividend is the number being divided"),
        ("half","division","the quantity is divided by two"),
        ("double","multiplication","the quantity is multiplied by two"),
        ("triple","multiplication","the quantity is multiplied by three"),
    ]
    for term,operation,definition in defs:
        for prefix in ("in arithmetic","when doing a calculation","in a calculation","in an integer expression"):
            for form in (f"{term} is a term used in {operation}",f"in {operation} {definition}",definition):
                stages["terminology"].add(prefix+" "+form)
    trusted={}
    for part in ("development","continuations","program"):
        for t,tag in old[part]: trusted[t]=tag
    for t,tag,_ in legacy(): trusted[t]=tag
    for t,tag in trusted.items():
        store(t,tag)
        for bad in ("do not "+t, t+" or subtract",t+" @b @b", "find the maximum after "+t):
            if allowed(bad):store(bad,"REJECT")
    rows={t:tag for t,tag in rows.items() if t not in collisions or t in trusted}
    stages={k:sorted(values) for k,values in stages.items()}
    data=sorted(rows.items())
    details=dict(supervised=len(data),supervised_skeletons=len({skeleton(t) for t,_ in data}),
                 direct_qwen=len(direct),qwen_batches=len(qwen),collisions=len(collisions),
                 stages={k:len(v) for k,v in stages.items()})
    return data,stages,trusted,details

def vocabulary(data,stages):
    mandatory={w for bank in grammar().values() for t,_ in bank for w in t.split()}
    mandatory.update(w for t,_,_ in legacy() for w in t.split())
    words=Counter(w for t,_ in data for w in t.split())
    for bank in stages.values():
        words.update(w for s in bank for w in s.split())
    tokens=["PAD","CLS","MASK","UNK","@a","@b"]+sorted(mandatory-{"@a","@b"})
    tokens.extend(w for w,n in words.most_common() if w not in tokens)
    return tokens[:224]

def encode(t,vocab):
    ids={w:i for i,w in enumerate(vocab)}
    seq=[1]+[ids.get(w,3) for w in t.split()]
    return (seq+[0]*(POS-len(seq))) if len(seq)<=POS else None

def metadata(data,stages,vocab,stage,arch,seed,parent=None,quant="float"):
    return dict(dataset=sha([data,stages]),tokenizer=sha(vocab),stage=stage,architecture=list(arch),
                seed=seed,parent=parent,revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                training_source=sha(Path(__file__).read_bytes()),quantization=quant,
                manifest=(HERE/"manifest.sha256").read_text().strip())

def load_checkpoint(path,expected,vocab=None):
    state=torch.load(path,weights_only=True,map_location="cpu")
    if state.get("meta")!=expected or (vocab is not None and state.get("vocab")!=vocab):
        raise ValueError(f"incompatible checkpoint: {path}")
    return state

def main():
    start=time.monotonic()
    torch.set_num_threads(2)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    data,stages,trusted,details=prepare_corpus()
    vocab=vocabulary(data,stages)
    OUT.mkdir(exist_ok=True)
    (HERE/"corpus-summary.json").write_text(json.dumps(details,indent=2)+"\n")
    def pack(rows):
        pairs=[(encode(t,vocab),label(l)) for t,l in rows if encode(t,vocab)]
        return tuple(torch.tensor(items,device=dev) for items in zip(*pairs))
    x,y=pack(data)
    vx,vy=pack(grammar()["validation"])
    cx,cy=pack(grammar()["calibration"])
    tx,ty=pack(trusted.items())
    # True ordered A/B bindings. A and B are different markers independent
    # of mention order in these contrastive examples.
    pairs=[
      ("subtract @a from @b","@b minus @a","@a minus @b"),
      ("take @a away from @b","remove @a from @b","take @b away from @a"),
      ("divide @a into @b","divide @b by @a","divide @a by @b"),
      ("@b mod @a","find the remainder of @b divided by @a","@a mod @b"),
      ("increase @a by @b","@a plus @b","decrease @a by @b"),
      ("the total of @a and @b","add @b and @a","do not add @a and @b"),
    ]
    result={}
    def model(arch,seed):
        torch.manual_seed(seed)
        return Model(len(vocab),*arch).to(dev)
    def save(m,name,arch,seed,parent=None,quant="float"):
        ident=metadata(data,stages,vocab,name,arch,seed,parent,quant)
        target=OUT/(name+".pt")
        torch.save(dict(config=arch,vocab=vocab,state={k:v.cpu() for k,v in m.state_dict().items()},meta=ident),target)
        load_checkpoint(target,ident,vocab)
        with torch.no_grad():
            v=m(vx,quant!="float")
            direction=(vy[:,0]==1)|(vy[:,0]==3)|(vy[:,0]==4)
            result[name]=dict(validation=int(correct(v,vy).sum()),total=len(vy),
                              direction=int(((v[:,8:10].argmax(1)==vy[:,1]) & direction).sum()),
                              direction_total=int(direction.sum()),calibration=int(correct(m(cx),cy).sum()),
                              parameters=sum(p.numel() for p in m.parameters()))
        print(name,result[name],flush=True)
        (HERE/"training.json").write_text(json.dumps(dict(stages=result,vocab=len(vocab),
            seconds=time.monotonic()-start,device=dev),indent=2)+"\n")
    def task(m,epochs,teacher=None):
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
        best=(-1,float("-inf")); stale=0
        for epoch in range(epochs):
            for i in torch.randperm(len(x),device=dev).split(128):
                opt.zero_grad()
                z=m(x[i]);loss=supervised(z,y[i])
                if teacher is not None:
                    soft=teacher[i]
                    trusted_mask=correct(soft,y[i])
                    for left,right in ((0,8),(8,10),(10,12)):
                        good=trusted_mask if left==10 else trusted_mask & y[i,2].bool()
                        if left==8: good=good & ((y[i,0]==1)|(y[i,0]==3)|(y[i,0]==4))
                        if good.any():
                            loss=loss+2*F.kl_div(F.log_softmax(z[good,left:right]/2,dim=1),
                               F.softmax(soft[good,left:right]/2,dim=1),reduction="batchmean")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1)
                opt.step()
            decay.step()
            with torch.no_grad():
                zv=m(vx)
                key=(int(correct(zv,vy).sum()),-float(supervised(zv,vy)))
            if key>best:
                best=key;stale=0
                weights={k:v.detach().clone() for k,v in m.state_dict().items()}
            else:stale+=1
            if stale>=3:break
        m.load_state_dict(weights)
    def mlm(m,bank,epochs):
        bank=[encode(t,vocab) for t in bank]
        a=torch.tensor([t for t in bank if t],device=dev)
        opt=torch.optim.AdamW(m.parameters(),lr=.0015)
        history=[]
        if not len(a): return history
        for epoch in range(epochs):
            correct_count=masked_count=0; error=0
            for i in torch.randperm(len(a),device=dev).split(128):
                v=a[i]; eligible=v>=6
                mask=eligible & (torch.rand(v.shape,device=dev)<.15)
                ix=(~mask.any(1)) & eligible.any(1)
                mask[ix,eligible[ix].long().argmax(1)]=True
                if not mask.any():continue
                opt.zero_grad()
                h=m.hidden(v.masked_fill(mask,2))
                scores=F.linear(h[mask],m.emb.weight)
                loss=F.cross_entropy(scores,v[mask])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1)
                opt.step()
                n=int(mask.sum())
                correct_count+=int((scores.argmax(1)==v[mask]).sum());masked_count+=n;error+=float(loss.detach())*n
            history.append(dict(epoch=epoch+1,loss=error/max(1,masked_count),accuracy=correct_count/max(1,masked_count),targets=masked_count))
        return history
    def contrast(m):
        inp=torch.tensor([encode(s,vocab) for triplet in pairs for s in triplet],device=dev)
        opt=torch.optim.AdamW(m.parameters(),lr=.0008)
        for _ in range(64):
            opt.zero_grad()
            h=F.normalize(m.hidden(inp)[:,0],dim=1).reshape(len(pairs),3,-1)
            pos=(h[:,0]*h[:,1]).sum(1);neg=(h[:,0]*h[:,2]).sum(1)
            loss=F.softplus(8*(neg-pos)).mean()+F.softplus(-8*(pos-.5)).mean()+F.softplus(8*(neg-.5)).mean()
            loss.backward();opt.step()
        return dict(retrieval=int((pos>neg).sum()),total=len(pairs),
                    equivalence=int((pos>.5).sum()+(neg<=.5).sum()),pairs=2*len(pairs))
    for width,ff,depth in ARCH:
        cfg=(width,ff,depth)
        m=model(cfg,336);task(m,7);save(m,f"screen-{width}-{depth}",cfg,336)
    full_pool=sorted({text for group in stages.values() for text in group})
    rng=__import__("random").Random(336)
    scale=(16,32,1)
    for budget in (5000,len(full_pool)):
        if budget>len(full_pool):continue
        m=model(scale,336)
        draw=rng.sample(full_pool,budget)
        history=mlm(m,draw,3)
        task(m,7)
        name=f"scale-{budget}"
        save(m,name,scale,336)
        result[name]["mlm"]=history
    teacher_arch=(128,256,4)
    teacher=model(teacher_arch,336);task(teacher,7);save(teacher,"teacher",teacher_arch,336)
    with torch.no_grad():soft=torch.cat([teacher(b) for b in x.split(128)])
    cfg=(16,32,1)
    for seed in (336,451,922):
        from copy import deepcopy
        base=model(cfg,seed);task(base,9);save(base,f"T1-{seed}",cfg,seed)
        m=model(cfg,seed)
        for phase in ("grammar","terminology","instructions"):
            history=mlm(m,stages.get(phase,[]),3)
            save(m,f"{phase}-{seed}",cfg,seed)
            result[f"{phase}-{seed}"]["mlm"]=history
        t2=deepcopy(m);task(t2,9);save(t2,f"T2-{seed}",cfg,seed,f"instructions-{seed}")
        result[f"contrast-probe-{seed}"]=contrast(m)
        save(m,f"contrast-{seed}",cfg,seed,f"instructions-{seed}")
        t3=deepcopy(m);task(t3,9);save(t3,f"T3-{seed}",cfg,seed,f"contrast-{seed}")
        history=mlm(m,stages.get("instructions",[]),2)
        task(m,9);save(m,f"T4-{seed}",cfg,seed,f"contrast-{seed}")
        if result["teacher"]["validation"]>result[f"T4-{seed}"]["validation"]:
            d=model(cfg,seed); task(d,9,soft);save(d,f"T5-{seed}",cfg,seed,"teacher")
            task(m,5,soft);save(m,f"T6-{seed}",cfg,seed,f"T4-{seed}")
    key=max((k for k in result if k.startswith(("T1-","T2-","T3-","T4-","T5-","T6-"))),
            key=lambda k:(result[k]["validation"],result[k]["calibration"]))
    seed=int(key.split("-")[-1])
    expected=metadata(data,stages,vocab,key,cfg,seed,parent=(
        f"instructions-{seed}" if key.startswith("T2") else f"contrast-{seed}" if key.startswith(("T3","T4"))
        else "teacher" if key.startswith("T5") else f"T4-{seed}" if key.startswith("T6") else None))
    cp=load_checkpoint(OUT/(key+".pt"),expected,vocab)
    m=model(cfg,seed);m.load_state_dict(cp["state"])
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    # Specialize to verified deployment examples, retaining all three heads.
    for _ in range(220):
        opt.zero_grad()
        loss=supervised(m(tx,True),ty)
        loss.backward();opt.step()
    save(m,"deploy",cfg,seed,key,"q5-fake")
    (HERE/"selected.json").write_text(json.dumps(dict(parent=key,stage="deploy"),indent=2)+"\n")
    print("selected",key,flush=True)
if __name__=="__main__": main()
