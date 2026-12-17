"""V3.1.1. Same width-16 student, expanded curriculum and closed release inventory."""
import json, random, re, time
from collections import Counter
from itertools import product
import torch
import torch.nn.functional as F
from fit import (HERE, ROOT, LANG, Model, sha, encode, mapped, prepare_corpus,
                 legacy, label, supervised, correct, metadata)
from export import arrays, inference

OUT = HERE / "release_model"
EXTRA = json.loads((HERE/"extra.json").read_text())
UNSEEN = json.loads((HERE/"unseen.json").read_text())

def bank(groups):
    return [(mapped(t),op) for op,forms in groups.items() for t in forms]

# The old V3.1 benchmark is now exposed. These are regression targets.
INITIAL = bank(LANG["development"]) + bank(LANG["final"]) + bank(EXTRA["initial"])
PROGRAM = bank(LANG["program"]) + bank(EXTRA["program"])
TAIL = bank(LANG["continuations"]) + bank(EXTRA["continuations"])
FORMS = INITIAL + PROGRAM + TAIL
TRUSTED = dict(FORMS + [(t,k) for t,k,_ in legacy()])
RESERVED = {t for t,_ in bank(UNSEEN)}
assert not RESERVED.intersection(TRUSTED)
assert len(TRUSTED) == len(set(FORMS + [(t,k) for t,k,_ in legacy()]))

def curriculum():
    old, stages, _, stats = prepare_corpus()
    rng = random.Random(311)
    new = json.loads((HERE/"supplement.json").read_text())
    prose = set(new["prose"])
    stages["terminology"] = sorted(set(stages["terminology"]) | prose)
    rows = dict(old)
    for t,k in new["commands"]:
        if t not in rows: rows[t]=k
    rows.update(TRUSTED)
    # Vary operand references, grammatical position and request style.
    # All variants retain operand identity, including reverse operations.
    descriptions = ("{}", "the number {}", "the value {}", "the integer {}", "the quantity {}")
    prefixes = ("","please","calculate","find","work out","please compute","tell me",
                "for my homework","could you calculate","help me calculate","can you work out",
                "in this calculation","using integer arithmetic","for this exercise")
    suffixes = ("","please","and give the answer","and give the result","using integer arithmetic")
    pool = {}
    for t,k in INITIAL:
        for a,b in product(descriptions,repeat=2):
            phrase=t.replace("@a",a.format("@a")).replace("@b",b.format("@b"))
            for before,after in product(prefixes,suffixes):
                s=" ".join(x for x in (before,phrase,after) if x)
                if len(s)>95 or len(s.split())>23 or 'the number the' in s or 'the value the' in s: continue
                if before and t.startswith(('what ','how ','give ','find ','calculate ','get ','return ')) and before not in ('please','for my homework','for this exercise'):continue
                if before and after and set(before.split())&set(after.split()):continue
                if s not in RESERVED: pool[s]=k
    # Supplement with negatives built from the same phrasing distribution.
    for t in rng.sample(sorted(pool),min(6500,len(pool))):
        bad=rng.choice(("never ","do not ","find the maximum after ","do not calculate "))+t
        if len(bad)<=95 and len(bad.split())<=23: rows[bad]="REJECT"
    for s in rng.sample(sorted(pool), min(len(pool),22000)):
        if s not in rows: rows[s]=pool[s]
    def allowed(t):
        return not any(p in t for p in RESERVED)
    rows={s:k for s,k in rows.items() if allowed(s) and len(s.split())<=23}
    assert all(rows[t]==k for t,k in TRUSTED.items())
    stages={k:sorted({s for s in v if allowed(s) and len(s.split())<=23}) for k,v in stages.items()}
    stages["instructions"]=sorted({t for t,k in rows.items() if k!="REJECT"})
    # Sequence pretraining uses real command chains, not number substitutions.
    all_text=set().union(*stages.values())
    chains=set()
    starts=[s for s,_ in INITIAL]+[p+" "+s for s,_ in PROGRAM for p in LANG["requests"]]
    for _ in range(1500000):
        if len(all_text)>=160000: break
        start=rng.choice(starts)
        if rng.random()<.45: start=rng.choice(LANG["contexts"])+" "+start
        for j in range(rng.choice((1,2))):
            start+=rng.choice((" then "," and then "))+rng.choice(TAIL)[0]
        if len(start)<=95 and len(start.split())<=23 and start not in all_text and allowed(start):
            all_text.add(start)
            chains.add(start)
    assert len(all_text)>=160000
    stages["chains"]=sorted(chains)
    mandatory={w for s in TRUSTED for w in s.split()}|set("please calculate for my homework could you find what is help me then and".split())
    counts=Counter(w for s in sorted(all_text) for w in s.split())
    vocab=["PAD","CLS","MASK","UNK","@a","@b"]+sorted(mandatory-{"@a","@b"})
    vocab.extend(w for w,_ in counts.most_common() if w not in vocab)
    vocab=vocab[:224]
    assert mandatory.issubset(vocab)
    # Ambiguity after out-of-vocabulary substitution is never a target.
    encoded={}
    for t,k in sorted(rows.items()):
        key=tuple(encode(t,vocab))
        if key in encoded and encoded[key][1]!=k: encoded[key]=(None,None)
        else: encoded.setdefault(key,(t,k))
    data=sorted((s,k) for s,k in encoded.values() if s)
    assert all((t,k) in data for t,k in TRUSTED.items())
    metrics=dict(distinct_text=len(all_text),stage_counts={k:len(v) for k,v in stages.items()},
                 supervised=len(data),trusted=len(TRUSTED),supplement_prose=len(prose),
                 supplement_commands=len(new["commands"]),vocabulary=len(vocab))
    return data,stages,vocab,metrics

def main(pretrain=True, seed=451, output=OUT, inherited_scale=False):
    started=time.monotonic()
    torch.set_num_threads(2)
    device="cuda" if torch.cuda.is_available() else "cpu"
    data,stages,vocab,metrics=curriculum()
    print(metrics,flush=True)
    output.mkdir(parents=True, exist_ok=True)
    lookup={w:i for i,w in enumerate(vocab)}
    def tensor(texts):
        return torch.tensor([[1]+[lookup.get(w,3) for w in s.split()]+[0]*(23-len(s.split())) for s in texts],device=device)
    def pack(rows):
        return tensor([s for s,k in rows]),torch.tensor([label(k) for s,k in rows],device=device)
    tx,ty=pack(list(TRUSTED.items()))
    x,y=pack(data)
    config=(16,32,1)
    if inherited_scale:
        data=list(TRUSTED.items())+random.Random(seed).sample(data, min(len(data), 16000))
    torch.manual_seed(seed)
    m=Model(len(vocab),*config).to(device)
    stats=[]
    def record(name):
        with torch.no_grad():
            score=int(correct(m(tx),ty).sum())
        print(name,score,flush=True)
        stats.append([name,score])
    def checkpoint(name):
        return dict(vocab=vocab,config=config,state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()},
                    meta=dict(stage=name,seed=seed,tokenizer=sha(vocab),manifest=sha((HERE/"manifest.jsonl").read_bytes()),
                        dataset=sha([data,stages]),source=sha((HERE/"release_train.py").read_bytes()),
                        quantization="q5-exact-ste" if name=="deploy" else "float"))
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    for stage in (("grammar","terminology","chains","instructions") if pretrain else ()):
        a=tensor(stages[stage])
        metrics[stage+"_distinct_ids"]=len(torch.unique(a.cpu(),dim=0))
        hits=total=0
        for idx in torch.randperm(len(a),device=device).split(256):
            v=a[idx]
            mask=(torch.rand(v.shape,device=device)<.15)&(v>=6)
            need=~mask.any(1)&(v>=6).any(1)
            mask[need,(v>=6)[need].long().argmax(1)]=True
            if not mask.any():continue
            h=m.hidden(v.masked_fill(mask,2))
            z=F.linear(h[mask],m.emb.weight)
            loss=F.cross_entropy(z,v[mask])
            opt.zero_grad();loss.backward();opt.step()
            hits+=int((z.argmax(1)==v[mask]).sum());total+=len(z)
        metrics[stage+"_masked_accuracy"]=hits/total
        record(stage)
    if pretrain: torch.save(checkpoint("masked"),output/"masked.pt")
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    for ep in range(8):
        for i in torch.randperm(len(x),device=device).split(256):
            loss=supervised(m(x[i]),y[i])
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1)
            opt.step()
        record("supervised-"+str(ep))
    torch.save(checkpoint("supervised"),output/"supervised.pt")
    # All authorized forms must work after Q5 projection and exact integer rounding.
    m.cpu()
    tx,ty=tx.cpu(),ty.cpu()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for ep in range(600):
        z=m(tx,True)
        loss=supervised(z,ty)
        opt.zero_grad();loss.backward();opt.step()
        if ep%100==99:record("specialize-"+str(ep))
    ids=[[int(i) for i in v if i] for v in tx]
    opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    for ep in range(40):
        params=arrays(dict(state=m.state_dict()))
        z=torch.tensor([inference(row,params,True) for row in ids],dtype=torch.float32)/1024
        passed=int(correct(z,ty).sum())
        if ep>=5 and passed==len(tx) and float(supervised(z,ty))<.02:break
        proxy=m(tx,True)
        loss=supervised(proxy+(z-proxy).detach(),ty)
        opt.zero_grad();loss.backward();opt.step()
    print("integer",passed,len(tx))
    if output == OUT: assert passed==len(tx)
    cp=checkpoint("deploy")
    torch.save(cp,output/"deploy.pt")
    metrics.update(stages=stats,device=device,seconds=time.monotonic()-started,exact_steps=ep, integer_trusted=passed, pretrain=pretrain, seed=seed, supervised_used=len(data))
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
if __name__=="__main__":main()
