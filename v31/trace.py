"""Independent integer tensor trace for the streamed two-head AVR schedule."""
import math
import numpy as np
from release_train import OUT, TRUSTED, encode
from export import arrays,EXP
import torch

def witness(ids,p):
    data=list(ids)
    width=p["emb"].shape[1]
    h=width//2
    scale=round(64*math.sqrt(h))
    def emit(x):
        data.extend(np.atleast_1d(x).tolist())
        return x
    def rnd(x,d):
        return np.sign(x)*((np.abs(x)+d//2)//d)
    def sat(x):
        return np.clip(x,-127,127)
    def embed(i):
        return emit(sat(p["emb"][ids[i]]+p["pos"][i]))
    def norm(x,g):
        denominator=math.isqrt((int(x@x)//width+1)*256)
        return emit(sat(rnd(rnd(x*512,denominator)*p[g],32)))
    def proj(x,m):
        return emit(sat(rnd(m@x,32)))
    q=proj(norm(embed(0),"g1"),p["q"])
    ctx=[]
    for j in range(2):
        sl=slice(j*h,(j+1)*h)
        keys=[proj(norm(embed(i),"g1"),p["k"][sl]) for i in range(len(ids))]
        dot=emit(np.array(keys)@q[sl])
        weights=np.asarray(EXP)[np.minimum(128,(dot.max()-dot+scale//2)//scale)]
        values=[]
        for i,w in enumerate(weights):
            emit(w)
            values.append(proj(norm(embed(i),"g1"),p["v"][sl]))
        ctx.extend(emit(rnd(weights@np.array(values),int(weights.sum()))))
    out=proj(np.asarray(ctx),p["o"])
    residual=emit(sat(embed(0)+out))
    up=emit(np.maximum(proj(norm(residual,"g2"),p["up"]),0))
    down=proj(up,p["down"])
    final=emit(sat(residual+down))
    emit(p["out"]@final)
    return data

def main():
    from fit import HERE
    cp=torch.load(OUT/"deploy.pt",map_location="cpu",weights_only=True)
    p=arrays(cp)
    cases=[]
    count=0
    for text in TRUSTED:
        ids=[i for i in encode(text,cp["vocab"]) if i]
        trace=witness(ids,p)
        digest=2166136261
        for value in trace:
            digest=((digest ^ (int(value) & 0xffffffff))*16777619) & 0xffffffff
        count+=len(trace)
        inputs=",".join(map(str,ids))
        scores=",".join(map(str,trace[-12:]))
        cases.append(f"{{{len(ids)},{{{inputs}}},{len(trace)},{digest}UL,{{{scores}}}}},")
    header="#pragma once\nstatic const struct {uint8_t n,ids[24]; uint32_t count,digest; int32_t scores[12];} trace_cases[] FLASH = {\n"
    (HERE/"trace.h").write_text(header+"\n".join(cases)+"\n};\n")
    print("Trace cases", len(cases), "intermediate values fingerprinted", count)
if __name__=="__main__":main()
