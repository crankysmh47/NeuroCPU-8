"""Export the V1-specialized quantized transformer and independent integer vectors."""
import json,math
import numpy as np
import torch
from train import HERE,ROOT,OUT,legacy,encode

EXP=[round(255*math.exp(-i/16)) for i in range(129)]
def quant(x): return np.rint(x.cpu().numpy()*32).clip(-127,127).astype(np.int64)
def clip(x): return np.clip(x,-127,127)
def div(x,y):
    x=np.asarray(x)
    return np.sign(x)*((np.abs(x)+y//2)//y)

def inference(ids,p,raw_logits=False):
    def mat(x,w): return clip(div(p[w]@x,32))
    def norm(x,g):
        root=math.isqrt((int(x@x)//len(x)+1)*256)
        return clip(div(div(x*512,root)*p[g],32))
    d=p["emb"].shape[1]; hd=d//2
    src=[norm(clip(p["emb"][t]+p["pos"][i]),"g1") for i,t in enumerate(ids)]
    q=mat(src[0],"q")
    k=np.array([mat(x,"k") for x in src])
    v=np.array([mat(x,"v") for x in src])
    ctx=[]
    trace=0
    for head in range(2):
        sl=slice(head*hd,(head+1)*hd)
        dot=k[:,sl]@q[sl]
        scale=round(64*math.sqrt(hd))
        index=np.minimum(128,(dot.max()-dot+scale//2)//scale)
        weights=np.asarray(EXP)[index]
        trace+=sum(int(w)*(i+1+head*24) for i,w in enumerate(weights))
        ctx.extend(div(weights@v[:,sl],int(weights.sum())))
    cls=clip(clip(p["emb"][1]+p["pos"][0])+mat(np.asarray(ctx),"o"))
    out=clip(cls+mat(np.maximum(0,mat(norm(cls,"g2"),"up")),"down"))
    raw=p["out"]@out
    if raw_logits: return raw.tolist()
    reverse=raw[9]-raw[8]
    valid=raw[11]>raw[10]
    scores=[raw[0],raw[1]-max(0,reverse),raw[1]+min(0,reverse),raw[2],raw[3],raw[4],raw[5]]
    return [int(s) if valid else 0 for s in scores],trace+sum((i+1)*int(x) for i,x in enumerate(out))

def arrays(cp):
    state=cp["state"]
    parts={k:quant(state["blocks.0."+k+(".weight" if k not in ("g1","g2") else "")])
           for k in ("q","k","v","o","up","down","g1","g2")}
    parts.update(emb=quant(state["emb.weight"]),pos=quant(state["pos"]),out=quant(state["out.weight"]))
    return parts

def dump():
    cp=torch.load(OUT/"qat.pt",weights_only=True,map_location="cpu")
    p=arrays(cp)
    fw=HERE/"weights.h"
    def array(name,values,ctype="int8_t"):
        data=np.asarray(values)
        dimensions="".join(f"[{n}]" for n in data.shape)
        def value(v):
            return "{"+",".join(value(x) for x in v)+"}" if isinstance(v,list) else str(v)
        return f"static const {ctype} w_{name}{dimensions} FLASH = {value(data.tolist())};\n"
    # MCU deployment receives the legacy scanner's IDs. Compact embedding rows
    # retain CLS and marked operands; all expanded vocabulary remains PC-side.
    ids=cp["vocab"]
    words=json.loads((ROOT/"generated/vectors.json").read_text())["vocabulary"]
    tokens=sorted({ids.index(s) for s in ("CLS","@a","@b")+tuple(w for w in words if w not in ("pad","n"))})
    remap={old:i for i,old in enumerate(tokens)}
    alias=[remap.get(ids.index(w),0) if w in ids else 0 for w in words]
    d=cp["config"][0]
    limited={**p,"emb":p["emb"][tokens],"pos":p["pos"][:5]}
    items={**limited,"alias":alias,"exp":EXP}
    data="".join(array(k,v,"uint8_t" if k in ("alias","exp") else "int8_t") for k,v in items.items())
    header=f"#pragma once\n#define DIM {d}\n#define HEAD {d//2}\n#define FF {cp['config'][1]}\n#define ATT_SCALE {round(64*math.sqrt(d//2))}\n"
    header+=f"#define CLS_ID {remap[1]}\n#define ARG1_ID {remap[ids.index('@a')]}\n#define ARG2_ID {remap[ids.index('@b')]}\n"
    fw.write_text(header+data)
    vectors=[]
    for form,tag,original in legacy():
        sequence=[i for i in encode(form,ids) if i]
        scores,trace=inference(sequence,p)
        predicted=["ADD","SUB","RSUB","MUL","DIV","MOD","DOUBLE"][int(np.argmax(scores))]
        assert predicted==tag and scores.count(max(scores))==1,(form,tag,scores)
        vectors.append(dict(form=form,tokens=original,scores=scores,trace=trace))
    (HERE/"vectors.json").write_text(json.dumps(dict(vectors=vectors,parameters=sum(x.size for x in p.values()),
        exported_parameters=sum(x.size for x in limited.values()),bytes=sum(np.asarray(v).size for v in items.values())),indent=2)+"\n")
    fs=["#pragma once","static const struct {uint8_t tokens[4]; int32_t scores[CLASSES]; int32_t trace;} vectors[] FLASH = {"]
    for v in vectors:
        fs.append("{"+str(v["tokens"]).replace("[","{").replace("]","}")+","+str(v["scores"]).replace("[","{").replace("]","}")+","+str(v["trace"])+"},")
    (HERE/"vectors.h").write_text("\n".join(fs+["};",""]))
if __name__=="__main__": dump()
