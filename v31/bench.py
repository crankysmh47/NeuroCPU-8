"""Freeze manual family banks and independent arithmetic expectations."""
from collections import Counter
import hashlib,json,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"experiment"))
from benchmark import OPS,UNARY,encode,outcome
LANG=json.loads((HERE/"language.json").read_text())
def render(form,x,y):
    return " ".join(str(x) if w=="x" else str(y) if w=="y" else w for w in form.split())
def oracle(first,x,y,tail=(),program=False):
    if first in UNARY:
        op,right=UNARY[first]
        start=[(16,x),(op,right)]
    else:
        rev=first.startswith("R")
        if rev: x,y=y,x
        op,right=OPS[first],y
        start=([(1,0),(1,1),(32,int(rev)),(op+16,int(not rev))] if program else [(16,x),(op,right)])
    steps=[(op,right)]
    for label,value in tail:
        steps.append(UNARY[label] if label in UNARY else (OPS[label],value))
        start.append(steps[-1])
    status,result=outcome(steps,(x,y))
    return encode(start+[(48,0),(0,0)]),status,result

def build():
    for split in ("validation","calibration","final"):
        base=[(k,f) for k,forms in LANG[split].items() for f in forms]
        for i,(op,form) in enumerate(base):
            variants=[("",None)]
            if split=="final":
                variants += [(p+" ",None) for p in LANG["contexts"]]
                variants += [("",(k,t)) for k,forms in LANG["continuations"].items() for t in forms]
            for prefix,tail in variants:
                for x,y in [(19,6),(-8,3)] if not (prefix or tail) else [(19,6)]:
                    # Lowering uses occurrence order; an x/y reversal in the
                    # surface is represented by its first-occurrence label.
                    text=prefix+render(form,x,y)
                    after=()
                    if tail: text+=" then "+render(tail[1],3,0); after=((tail[0],3),)
                    if len(text)>95: continue
                    a,b=(y,x) if "y" in form.split() and form.split().index("y")<form.split().index("x") else (x,y)
                    expected=oracle(op,a,b,after)
                    yield dict(split=split,family=form,text=text,label=op,category="composition" if tail else "context" if prefix else "standalone",bindings=[],expected=expected)
            if split=="final":
                for prefix,suffix in [("do not ",""),("show the maximum after you ",""),(""," or divide 3 by 2"),(""," unless the result is negative"),(""," and double"),(""," 47"),("square the result after you ",""),(""," and then then add 2"),("never ",""),(""," and maybe subtract")]:
                    text=prefix+render(form,19,6)+suffix
                    if len(text)<=95:
                        yield dict(split=split,family=prefix+form+suffix,text=text,label="REJECT",category="invalid",bindings=[],expected=[None,1,None])
        if split=="final":
            for op,forms in LANG["program"].items():
                for form in forms:
                    for prefix in LANG["requests"]:
                        for tail in [None,("DOUBLE","double the result"),("HALF","halve the result")]:
                            text=prefix+" "+form+(" then "+tail[1] if tail else "")
                            if len(text)>95:continue
                            after=((tail[0],0),) if tail else ()
                            yield dict(split="program-regression",family=form,text=text,label=op,category="program",bindings=[19,6],expected=oracle(op,19,6,after,True))
    for op,form in [("ADD","pool the denominations x and y"),("RSUB","by how much does y exceed x"),("MUL","use x lots each containing y"),("RDIV","how many integer portions of x belong in y"),("RMOD","the residue for modulus x applied to y")]:
        # These challenge forms do not enter the bounded firmware grammar.
        a,b=(6,19) if form.split().index("y")<form.split().index("x") else (19,6)
        effective="SUB" if form.startswith("by how") else op
        yield dict(split="challenge",family=form,text=render(form,19,6),label=effective,category="challenge",bindings=[],expected=oracle(effective,a,b))
def load():
    raw=(HERE/"manifest.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(HERE/"manifest.sha256").read_text().strip()
    return [json.loads(line) for line in raw.splitlines()]
if __name__=="__main__":
    rows=list(build())
    raw="".join(json.dumps(r,sort_keys=True)+"\n" for r in rows).encode("ascii")
    with (HERE/"manifest.jsonl").open("xb") as f:f.write(raw)
    (HERE/"manifest.sha256").write_text(hashlib.sha256(raw).hexdigest()+"\n")
    print(Counter(r["split"] for r in rows))
