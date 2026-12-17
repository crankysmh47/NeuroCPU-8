"""Independent integer tensor trace for the streamed two-head AVR schedule."""
import math
import numpy as np
from fit import OUT,encode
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
    ids=[i for i in encode("increase @a by @b",cp["vocab"]) if i]
    trace=witness(ids,p)
    def arr(ctype,var,items):return f"static const {ctype} {var}[] FLASH = {{"+",".join(map(str,items))+"};\n"
    (HERE/"trace.h").write_text("#pragma once\n"+arr("uint8_t","trace_ids",ids)+arr("int32_t","trace_expected",trace))
    print("Exact intermediate witness values",len(trace))
if __name__=="__main__":main()
