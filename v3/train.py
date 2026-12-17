"""Train a tiny encoder in independent self-supervised and task stages."""
import copy,json,random,re,time
from collections import Counter
from difflib import SequenceMatcher
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from manifest import HERE,load
import sys
sys.path.insert(0,str(HERE.parent/"v21"))
from data import normalize,skeleton,components,attest

OPS="ADD SUB MUL DIV MOD DOUBLE TRIPLE HALF".split()
ROOT=HERE.parent
OUT=HERE/"checkpoints"
POS=24

def legacy():
    rows=json.loads((ROOT/"generated/vectors.json").read_text())["vectors"]
    def rename(t):
        i=iter(("@a","@b"))
        return " ".join(next(i) if w=="n" else w for w in t.split())
    return [(rename(r["form"]),r["label"],r["tokens"]) for r in rows]

def label(name):
    op=name[1:] if name in ("RSUB","RDIV","RMOD") else name
    return (OPS.index(op) if op in OPS else -1,int(op!=name),int(op in OPS))

def corpus():
    original=[json.loads(l) for l in (ROOT/"v22/training.jsonl").read_text().splitlines()]
    for r in map(json.loads,(HERE/"qwen.jsonl").read_text().splitlines()):
        original.extend((re.sub(r"\bq\b","@b",re.sub(r"\bp\b","@a",s)),r["label"],"qwen-v3") for s in r["verified"])
    held={skeleton(t) for r in load() for t in components(r["text"])}
    cache={}
    pool={}
    clashes=set()
    for text,tag,_ in original:
        text=normalize(text)
        key=skeleton(text)
        if key not in cache:
            cache[key]=key in held or any(min(len(k),len(key))>=5 and abs(len(k)-len(key))<2 and
                SequenceMatcher(None,k,key,autojunk=False).ratio()>=.88 for k in held)
        if cache[key] or not attest(text,tag): continue
        if text in pool and pool[text]!=tag: clashes.add(text)
        pool[text]=tag
    return [(t,l) for t,l in pool.items() if t not in clashes]

def vocab(data,cap=192):
    ids=["PAD","CLS","MASK","UNK","@a","@b","WB"]+list("abcdefghijklmnopqrstuvwxyz")
    # Prioritize legacy words so the firmware lookup never uses fallback.
    ids+=sorted({w for t,_,_ in legacy() for w in t.split()}-set(ids))
    counts=Counter(w for t,_ in data for w in t.split())
    return (ids+[w for w,n in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0])) if w not in ids])[:cap]

def encode(t,ids):
    lookup={s:i for i,s in enumerate(ids)}
    seq=[1]
    for w in t.split():
        if w in lookup: seq.append(lookup[w])
        else: seq.extend([lookup["WB"],*(lookup.get(c,3) for c in w)])
    return (seq+[0]*(POS-len(seq))) if len(seq)<=POS else None

def fake(x):
    return x+(torch.round(x*32).clamp(-127,127)/32-x).detach()

class Block(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        for k in "q k v o".split(): setattr(self,k,nn.Linear(d,d,bias=False))
        self.up=nn.Linear(d,f,bias=False)
        self.down=nn.Linear(f,d,bias=False)
        self.g1=nn.Parameter(torch.ones(d))
        self.g2=nn.Parameter(torch.ones(d))
    def forward(self,x,mask,qat=False):
        d=x.shape[-1]
        qu=fake if qat else lambda z:z
        def linear(m,z): return qu(F.linear(z,qu(m.weight)))
        def norm(z,g):
            eps=1/1024 if qat else 1e-5
            return qu(z*torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+eps)*qu(g))
        z=norm(x,self.g1)
        q,k,v=[linear(m,z).reshape(x.shape[0],x.shape[1],2,d//2).transpose(1,2) for m in (self.q,self.k,self.v)]
        a=q@k.transpose(-2,-1)/(d//2)**.5
        a=a.masked_fill(mask[:,None,None,:],-10000).softmax(-1)
        t=qu((a@v).transpose(1,2).reshape_as(x))
        x=qu(x+linear(self.o,t))
        return qu(x+linear(self.down,linear(self.up,norm(x,self.g2)).relu()))

class Model(nn.Module):
    def __init__(self,v,d,f,l):
        super().__init__()
        self.emb=nn.Embedding(v,d,padding_idx=0)
        self.pos=nn.Parameter(torch.randn(POS,d)*.08)
        self.blocks=nn.ModuleList(Block(d,f) for _ in range(l))
        self.out=nn.Linear(d,12,bias=False)
    def hidden(self,x,qat=False):
        qu=fake if qat else lambda z:z
        h=qu(qu(self.emb(x))+qu(self.pos))
        for b in self.blocks: h=b(h,x==0,qat)
        return h
    def forward(self,x,qat=False):
        h=self.hidden(x,qat)[:,0]
        return F.linear(h,fake(self.out.weight) if qat else self.out.weight)

def supervised(z,y):
    valid=y[:,2].bool()
    direction=valid & ((y[:,0]==1)|(y[:,0]==3)|(y[:,0]==4))
    loss=F.cross_entropy(z[:,10:],y[:,2])
    if valid.any(): loss=loss+F.cross_entropy(z[valid,:8],y[valid,0])
    if direction.any(): loss=loss+F.cross_entropy(z[direction,8:10],y[direction,1])
    return loss

def correct(z,y):
    valid=y[:,2].bool()
    direction=valid & ((y[:,0]==1)|(y[:,0]==3)|(y[:,0]==4))
    return ((z[:,10:].argmax(1)==y[:,2]) & (~valid | (z[:,:8].argmax(1)==y[:,0])) &
            (~direction | (z[:,8:10].argmax(1)==y[:,1])))

def main():
    begin=time.monotonic()
    torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    data=corpus()
    ids=vocab(data)
    def identity(text,tag):
        # Do not equate a binary expression, a reusable request and an
        # accumulator update merely because their operation labels agree.
        arity=text.count("@a")+text.count("@b")
        mode="runtime" if arity==0 and tag not in ("DOUBLE","TRIPLE","HALF","REJECT") else arity
        return str((tag,mode))
    use=[(encode(t,ids),label(l),identity(t,l)) for t,l in data if encode(t,ids) is not None]
    x=torch.tensor([a for a,_,_ in use],device=device)
    y=torch.tensor([b for _,b,_ in use],device=device)
    groups=torch.tensor([sorted(set(v[2] for v in use)).index(l) for _,_,l in use],device=device)
    vx=[];vy=[]
    for row in load():
        if row["split"]!="validation": continue
        seq=encode(normalize(row["text"]),ids)
        if seq: vx.append(seq);vy.append(label(row["labels"][0] if row["labels"] else "REJECT"))
    vx=torch.tensor(vx,device=device);vy=torch.tensor(vy,device=device)
    lx=torch.tensor([encode(t,ids) for t,_,_ in legacy()],device=device)
    ly=torch.tensor([label(l) for _,l,_ in legacy()],device=device)
    OUT.mkdir(exist_ok=True)
    stats={}
    def new(config,seed):
        torch.manual_seed(seed)
        return Model(len(ids),*config).to(device)
    def save(key,m,config):
        torch.save(dict(vocab=ids,config=config,state=m.cpu().state_dict()),OUT/(key+".pt"))
        m.to(device)
    def optimize(m,mode,epochs,teacher=None,legacy_only=False):
        opt=torch.optim.AdamW(m.parameters(),lr=.002 if mode!="qat" else .0007)
        loss=None
        for ep in range(epochs):
            batches=torch.randperm(len(x),device=device).split(128) if not legacy_only else [None]*12
            for batch in batches:
                a,b=(lx,ly) if batch is None else (x[batch],y[batch])
                opt.zero_grad()
                if mode=="mlm":
                    mask=(a>=7)&(torch.rand(a.shape,device=device)<.15)
                    mask[~mask.any(1),1]=True
                    h=m.hidden(a.masked_fill(mask,2))
                    loss=F.cross_entropy(F.linear(h[mask],m.emb.weight),a[mask])
                elif mode=="contrast":
                    h=F.normalize(m.hidden(a)[:,0],dim=1)
                    g=groups[batch]
                    eq=(g[:,None]==g[None,:])
                    sim=h@h.T
                    off=~torch.eye(len(g),dtype=torch.bool,device=device)
                    loss=F.binary_cross_entropy_with_logits(8*(sim[off]-.45),eq[off].float())
                    if eq.sum()>len(g):
                        pos=(eq&off).float()
                        logp=F.log_softmax((sim/.12).masked_fill(~off,-1e4),dim=1)
                        loss=loss-.2*((pos*logp).sum(1)/pos.sum(1).clamp_min(1)).mean()
                else:
                    score=m(a,mode=="qat")
                    loss=supervised(score,b)
                    if teacher is not None:
                        with torch.no_grad(): soft=teacher(a); keep=correct(soft,b)
                        for col in (slice(0,8),slice(8,10),slice(10,12)):
                            use=keep & (b[:,2]>0) if col.start<10 else keep
                            if col.start==8: use=use & ((b[:,0]==1)|(b[:,0]==3)|(b[:,0]==4))
                            if use.any():
                                loss=loss+.5*4*F.kl_div(F.log_softmax(score[use,col]/2,dim=-1),
                                    F.softmax(soft[use,col]/2,dim=-1),reduction="batchmean")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1)
                opt.step()
        return float(loss.detach().cpu())
    def assess(m,key,config,loss=None):
        with torch.no_grad():
            stats[key]=dict(validation=int(correct(m(vx),vy).sum()),validation_total=len(vy),
                            legacy=int(correct(m(lx,key=="qat"),ly).sum()),parameters=sum(p.numel() for p in m.parameters()),loss=loss)
        save(key,m,config)
        print(key,stats[key],flush=True)
    small=(16,32,1)
    teacher_cfg=(128,256,4)
    teacher=new(teacher_cfg,336)
    assess(teacher,"teacher",teacher_cfg,optimize(teacher,"task",4))
    for conf in ((24,48,2),(32,64,1)):
        m=new(conf,336)
        assess(m,"screen"+str(conf[0]),conf,optimize(m,"task",2))
    for seed in (336,451,922):
        s=str(seed)
        m=new(small,seed)
        assess(m,"init-"+s,small)
        random_model=copy.deepcopy(m)
        assess(random_model,"T1-"+s,small,optimize(random_model,"task",3))
        assess(m,"MLM-"+s,small,optimize(m,"mlm",3))
        m2=copy.deepcopy(m)
        assess(m2,"T2-"+s,small,optimize(m2,"task",3))
        assess(m,"contrast-"+s,small,optimize(m,"contrast",2))
        assess(m,"T3-"+s,small,optimize(m,"task",3))
        if stats["teacher"]["validation"]>stats["T3-"+s]["validation"]:
            t4=new(small,seed)
            assess(t4,"T4-"+s,small,optimize(t4,"task",3,teacher))
            assess(m,"T5-"+s,small,optimize(m,"task",2,teacher))
    eligible=[k for k in stats if k.startswith(("T1-","T2-","T3-","T4-","T5-"))]
    selected=max(eligible,key=lambda k:(stats[k]["validation"],stats[k]["legacy"]))
    cp=torch.load(OUT/(selected+".pt"),weights_only=True)
    m=new(small,336)
    m.load_state_dict(cp["state"])
    # Deliberately specialize a separate Level 1 candidate to V1 grammar.
    assess(m,"v1-specialized",small,optimize(m,"task",14,legacy_only=True))
    assess(m,"qat",small,optimize(m,"qat",12,legacy_only=True))
    result=dict(device=device,corpus=len(data),skeletons=len({skeleton(t) for t,_ in data}),
                encodable=len(use),selected=selected,seconds=time.monotonic()-begin,stages=stats)
    (HERE/"training.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__": main()
