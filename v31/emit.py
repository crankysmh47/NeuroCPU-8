"""Generate a label-free grammar table and the standalone Q5 model."""
import json,math,sys
import numpy as np
import torch
from fit import HERE,ROOT,OUT,LANG,grammar,encode,legacy
from export import arrays,inference,EXP

def classify(ids,p):
    raw=inference(ids,p,True)
    rank=sorted(range(8),key=lambda i:raw[i],reverse=True)
    op=rank[0]
    reverse=int(raw[9]>raw[8])
    reject=raw[10]>=raw[11] or raw[op]==raw[rank[1]] or (op in (1,3,4) and raw[8]==raw[9])
    return op,reverse,reject

def c_array(name,values,ctype="int8_t"):
    data=np.asarray(values)
    def emit(x):
        return "{"+",".join(map(emit,x))+"}" if isinstance(x,list) else str(x)
    dimensions="".join(f"[{n}]" for n in data.shape)
    return f"static const {ctype} {name}{dimensions} FLASH = {emit(data.tolist())};\n"

def build():
    cp=torch.load(OUT/"deploy.pt",map_location="cpu",weights_only=True)
    from fit import sha
    assert cp["meta"]["tokenizer"]==sha(cp["vocab"])
    assert cp["meta"]["manifest"]==(HERE/"manifest.sha256").read_text().strip()
    assert cp["meta"]["quantization"] in ("q5-fake","q5-exact-ste")
    vocab=cp["vocab"]
    p=arrays(cp)
    ids={w:i for i,w in enumerate(vocab)}
    old=json.loads((ROOT/"generated/vectors.json").read_text())
    alias=[ids.get(w,0) for w in old["vocabulary"]]
    d=cp["config"][0]
    def margins(raw):
        op_order=sorted(range(8),key=lambda i:raw[i],reverse=True)
        return (raw[11]-raw[10],raw[op_order[0]]-raw[op_order[1]],
                abs(raw[9]-raw[8]) if op_order[0] in (1,3,4) else 9223372036854775807)
    from train import label as heads
    def observations(bank):
        for text,cls in bank:
            seq=[i for i in encode(text,vocab) if i]
            raw=inference(seq,p,True)
            op,rev,reject=classify(seq,p)
            want,back,_=heads(cls)
            yield margins(raw),not reject and op==want and (op not in (1,3,4) or rev==back)
    from itertools import product
    trained=list(observations(grammar()["development"]+grammar()["program"]+grammar()["continuations"]))
    cal=list(observations(grammar()["calibration"]))
    candidates=[]
    for cut in product((0,128,256,512,1024),repeat=3):
        accepts=lambda margin:all(a>b for a,b in zip(margin,cut))
        if any(ok and not accepts(margin) for margin,ok in trained):continue
        good=sum(ok and accepts(margin) for margin,ok in cal)
        bad=sum(not ok and accepts(margin) for margin,ok in cal)
        candidates.append((good-2*bad,good,-sum(cut),cut,bad))
    _,good,_,threshold,bad=max(candidates)
    (HERE/"calibration.json").write_text(json.dumps(dict(threshold=threshold,correct=good,
        wrong_accepted=bad,total=len(cal),evaluated=len(candidates)),indent=2)+chr(10))
    header=f"#pragma once\n#define DIM {d}\n#define HEAD {d//2}\n#define FF {cp['config'][1]}\n#define ATT_SCALE {round(64*math.sqrt(d//2))}\n"
    payload="".join(c_array("w_"+k,arr) for k,arr in p.items())
    payload+=c_array("w_exp",EXP,"uint8_t")+c_array("w_alias",alias,"uint8_t")
    (HERE/"weights.h").write_text(header+payload)
    gram="#pragma once\n"+c_array("language_cut",threshold,"uint16_t")
    def pack(name,rows,arity=None):
        nonlocal gram
        data=[]
        for i,row in enumerate(rows):
            if isinstance(row,tuple): row=row[0]
            cell=[ids[w] for w in row.split()]
            assert len(cell)<=23,row
            data.extend([len(cell),*cell])
        gram+=c_array(name,data+[0],"uint8_t")
    g=grammar()
    pack("forms",[x for partition in ("development","validation","calibration","final") for x in g[partition]])
    pack("guarded_forms",g["development"])
    pack("follow",g["continuations"])
    pack("reusable_forms",g["program"])
    lex=[0]
    gram+="static const char lexicon[] FLASH =\n"
    kept=[w for w in vocab if w.islower() and w.isalpha()]
    offsets=[]
    offset=0
    for w in kept:
        gram+=f'    "{w}\\0"\n'
        offsets.append(offset)
        offset+=len(w)+1
    gram+="    ;\n"+c_array("lex_offsets",offsets,"uint16_t")
    gram+=c_array("lex_ids",[ids[w] for w in kept],"uint8_t")
    (HERE/"grammar.h").write_text(gram)
    vectors=[]
    for text,l,old_tokens in legacy():
        seq=[i for i in encode(text,vocab) if i]
        scores,trace=inference(seq,p)
        selected=["ADD","SUB","RSUB","MUL","DIV","MOD","DOUBLE"][int(np.argmax(scores))]
        assert selected==l and scores.count(max(scores))==1,(text,l,scores)
        vectors.append(dict(form=text,tokens=old_tokens,scores=scores,trace=trace))
    (HERE/"vectors.json").write_text(json.dumps(dict(vectors=vectors,parameter_bytes=sum(x.size for x in p.values()),
        neural_bytes=sum(x.size for x in p.values())+len(EXP)+len(alias)),indent=2)+"\n")
    fs=["#pragma once","static const struct {uint8_t tokens[4]; int32_t scores[CLASSES]; int32_t trace;} vectors[] FLASH = {"]
    for v in vectors:
        fs.append("{"+str(v["tokens"]).replace("[","{").replace("]","}")+","+str(v["scores"]).replace("[","{").replace("]","}")+","+str(v["trace"])+"},")
    (HERE/"vectors.h").write_text("\n".join(fs+["};",""]))
if __name__=="__main__":build()
