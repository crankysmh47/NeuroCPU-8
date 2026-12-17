"""Audit inherited data, remove holdout overlaps and add reviewed local probes."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import json
import random
import re

from bench import HERE, read
from data import attest, components, normalize, skeleton
from train import prepare, vocab_for

def prior_audit():
    base=HERE.parent/"v21"
    data=[json.loads(x) for x in (base/"training-forms.jsonl").read_text().splitlines()]
    from manifest import load
    exposed=[r for r in load() if r["split"]=="final"]
    final=[r for r in exposed if r["labels"]]
    counts={}
    reasons={}
    for size in (128,192,256,384,512,906):
        vocab=vocab_for(data,size)
        verdict=Counter(prepare(r["text"],vocab)[1] or "passed" for r in final)
        counts[len(vocab)]=verdict["passed"]
        reasons[len(vocab)]=verdict
    import torch
    from benchmark import baseline
    from fixed import Fixed
    from gru import GRU
    from train import evaluate, logit_plan
    selection=json.loads((base/"selected.json").read_text())
    cp=torch.load(base/"models"/(selection["model"]+".pt"),map_location="cpu",weights_only=True)
    model=GRU(len(cp["vocab"]),*cp["config"])
    model.load_state_dict(cp["state"])
    fixed=Fixed(model)
    lib=baseline()
    plan=logit_plan(exposed,lambda texts:fixed.infer(texts,cp["vocab"]),cp["vocab"],lib)
    # V2.1 evaluator itself accepts scalar thresholds. Its per-class
    # argmax margins can be shifted so the original zero comparison applies.
    routing,guesses,margins,blocked=plan
    from benchmark import CLASSES
    thresholds=[selection["margin"][CLASSES[i]] for i in guesses]
    replay=evaluate(exposed,(routing,guesses,margins-thresholds,blocked),lib)["total"]
    return dict(total=len(final),counts=counts,reasons=reasons,replayed_v21=replay,
                inherited_classes=Counter(r[1] for r in data),
                inherited_sources=Counter(r[2] for r in data),
                missing=[w for w in "dividend start join quantities factors recipients splitting grouping".split()
                         if not any(w in t.split() for t,_,_ in data)]),data

def clean():
    audit,original=prior_audit()
    frozen=read()
    reserved={normalize(t) for r in frozen for t in components(r["text"])}
    groups=defaultdict(list)
    for shape in {skeleton(t) for t in reserved}:
        groups[len(shape)].append(shape)
    reasons=Counter()
    qwen=[]
    qfile=HERE/"qwen.jsonl"
    if qfile.exists():
        for raw in map(json.loads,qfile.read_text().splitlines()):
            for line in raw["verified"]:
                line=re.sub(r"\bp\b","@a",line)
                line=re.sub(r"\bq\b","@b",line)
                qwen.append((line,raw["label"],"v22-qwen"))
    rows={}
    conflicts=set()
    cached={}
    skeleton_counts=Counter()
    rng=random.Random(922)
    rng.shuffle(original)
    priority=lambda row: row[2].startswith("context")
    for text,label,source in qwen+sorted(original,key=priority):
        text=normalize(text)
        shape=skeleton(text)
        if not text or len(text.split())>20:
            reasons["length"]+=1
            continue
        if shape not in cached:
            cached[shape]=any(shape==other or (min(len(shape),len(other))>=5 and
                SequenceMatcher(None,shape,other,autojunk=False).ratio()>=.88)
                for n in range(max(0,len(shape)-1),len(shape)+2) for other in groups[n])
        if text in reserved or cached[shape]:
            reasons["holdout_overlap"]+=1
            continue
        if not attest(text,label) or (label!="REJECT" and re.search(
              r"\b(?:fraction|percent|decimal|round|rounding|absolute|ratio|floor|ceiling)\b",text)):
            reasons["uncertain_meaning"]+=1
            continue
        if text in rows:
            if rows[text][0]!=label: conflicts.add(text)
            reasons["normalize_duplicate"]+=1
            continue
        if source.startswith("context") and skeleton_counts[(shape,label)]>=3:
            reasons["context_cap"]+=1
            continue
        rows[text]=(label,source)
        skeleton_counts[(shape,label)]+=1
    corpus=[(t,*metadata) for t,metadata in sorted(rows.items()) if t not in conflicts]
    assert not (reserved & {t for t,_,_ in corpus})
    reasons["label_collisions"]=len(conflicts)
    audit.update(clean_counts=dict(Counter(l for _,l,_ in corpus)),
                 clean_sources=dict(Counter(s for _,_,s in corpus)),filters=dict(reasons),
                 unique=len(corpus),skeletons=len({skeleton(t) for t,_,_ in corpus}))
    (HERE/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    (HERE/"training.jsonl").write_text("".join(json.dumps(x)+"\n" for x in corpus))
    print(json.dumps(audit,indent=2),flush=True)

if __name__=="__main__":
    clean()
