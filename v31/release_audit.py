import ctypes as c,json,torch, numpy as np
from release_train import OUT, HERE, ROOT, TRUSTED, UNSEEN, bank, encode, label
from export import arrays,inference
from verify import compile_one
from bench import render,oracle

def main():
    cp=torch.load(OUT/"deploy.pt",weights_only=True,map_location="cpu")
    p=arrays(cp)
    lib=c.CDLL(str(ROOT/"host/neuro.dll"))
    lib.compile.restype=lib.vm_run.restype=c.c_uint8
    lib.infer_ids.argtypes=[c.POINTER(c.c_uint8),c.c_uint8,c.POINTER(c.c_int32)]
    def ids(t):return [i for i in encode(t,cp["vocab"]) if i]
    def correctly(t,tag,parts):
        logits=inference(ids(t),parts,True)
        op,rev,_=label(tag)
        return (np.argmax(logits[:8])==op and logits[11]>logits[10] and
               (op not in (1,3,4) or np.argmax(logits[8:10])==rev))
    for t in TRUSTED:
        seq=ids(t)
        out=(c.c_int32*12)()
        lib.infer_ids((c.c_uint8*len(seq))(*seq),len(seq),out)
        assert list(out)==inference(seq,p,True),t
    variants={"normal":p,"uniform":{**p,"q":np.zeros_like(p["q"])},
              "disabled":{**p,"o":np.zeros_like(p["o"])},
              "no_position":{**p,"pos":np.zeros_like(p["pos"])}}
    counts={k:int(sum(correctly(t,l,a) for t,l in TRUSTED.items())) for k,a in variants.items()}
    rows=[]
    for t,l in bank(UNSEEN):
        text=t.replace("@a","19").replace("@b","6")
        got,calls=compile_one(lib,text,[])
        rows.append(dict(text=text,exact=got==list(oracle(l,19,6)),executed=got[0] is not None,
                         known_words=all(w in cp["vocab"] for w in t.split()),calls=calls,
                         raw_semantic=bool(correctly(t,l,p))))
    result=dict(parity=len(TRUSTED),ablation=counts,unseen=rows)
    (HERE/"release_model"/"audit.json").write_text(json.dumps(result,indent=2)+chr(10))
    print(counts,"unseen",len(rows),sum(r["exact"] for r in rows),sum(r["executed"] for r in rows))
if __name__=="__main__":main()
