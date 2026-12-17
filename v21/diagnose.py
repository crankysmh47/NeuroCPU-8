"""Attribute V2 valid misses before considering V2.1 training."""
from collections import Counter
import json
import numpy as np
import torch
from manifest import HERE
from benchmark import CLASSES, OPS, baseline, normalized, report, run
from fixed import Fixed
from gru import Candidate, DENIED, GRU, infer_float, load_rows, parse, signed_values

def load_v2():
    path=HERE.parent/"experiment/checkpoints/12x32.pt"
    cp=torch.load(path,weights_only=True,map_location="cpu")
    model=GRU(len(cp["vocab"]),*cp["config"])
    model.load_state_dict(cp["state"])
    fixed=Fixed(model)
    def score(rows,lib):
        results={}
        for t in (0,16384):
            c=Candidate(lambda x:fixed.infer(x,cp["vocab"]),cp["vocab"],lib,t)
            values=iter(c.execute_batch(rows))
            results[str(t)]=report(rows,lambda _:next(values))
        return results
    return score

def main():
    torch.set_num_threads(2)
    path=HERE.parent/"experiment/checkpoints/12x32.pt"
    cp=torch.load(path,weights_only=True,map_location="cpu")
    vocab=cp["vocab"]
    model=GRU(len(vocab),*cp["config"])
    model.load_state_dict(cp["state"])
    model.eval()
    fx=Fixed(model)
    lib=baseline()
    candidate=Candidate(lambda x:fx.infer(x,vocab),vocab,lib,16384)
    rows=[r for r in load_rows() if r["split"]=="test" and r["labels"]]
    reasons=Counter()
    detail=Counter()
    independent=Counter()
    for row in rows:
        text=row["text"]
        if run(lib,text,row["bindings"])[0] is not None:
            reasons["legacy"]=reasons["legacy"]+1
            continue
        reusable,clauses=parse(text)
        normalized_clauses=[normalized(t) for t in clauses]
        independent["segmentation"]+=len(clauses)!=len(row["labels"])
        independent["tokenization"]+=any(signed_values(t) is None for t in clauses)
        all_words={w for t in normalized_clauses for w in t.split()}
        independent["oov"]+=bool(all_words-vocab.keys())
        independent["denylist"]+=bool(all_words&DENIED)
        expanded_vocab={**vocab,**dict.fromkeys(all_words,1)}
        independent["screen_without_oov"]+=Candidate(candidate.infer,expanded_vocab,lib).prepare(text) is None
        if len(clauses)!=len(row["labels"]):
            reasons["segmentation"]+=1
            continue
        phrases=normalized_clauses
        raw_int=fx.infer(phrases,vocab)
        raw_float=infer_float(model,phrases,vocab)
        raw_guess=[CLASSES[i] for i in raw_int.argmax(1)]
        independent["raw_semantic_mismatch"]+=raw_guess!=row["labels"]
        independent["raw_direction_mismatch"]+=any(
            a in OPS and b in OPS and OPS[a]==OPS[b] and a!=b for a,b in zip(row["labels"],raw_guess))
        independent["float_int_argmax_mismatch"]+=bool(np.any(raw_int.argmax(1)!=raw_float.argmax(1)))
        if any(signed_values(t) is None for t in clauses):
            reasons["tokenization"]+=1
            continue
        unknown={w for t in phrases for w in t.split() if w not in vocab}
        if unknown:
            reasons["unknown_word"]+=1
            detail.update(unknown)
            continue
        if any(w in DENIED for t in phrases for w in t.split()) or candidate.prepare(text) is None:
            reasons["grammar_screen"]+=1
            continue
        scores=fx.infer(phrases,vocab)
        floats=infer_float(model,phrases,vocab)
        guesses=[CLASSES[i] for i in scores.argmax(1)]
        if np.any(scores.argmax(1)!=floats.argmax(1)):
            detail["quant_float_prediction_disagreement"]+=1
        if guesses!=row["labels"]:
            direction=any(a in OPS and b in OPS and OPS[a]==OPS[b] and a!=b
                          for a,b in zip(row["labels"],guesses))
            reasons["wrong_direction" if direction else "wrong_semantics"]+=1
        elif np.any(np.diff(np.sort(scores,axis=1)[:,-2:],axis=1)<=16384):
            reasons["confidence_reject"]+=1
        else:
            reasons["correct_neural"]+=1
    assert sum(reasons.values())==len(rows)
    result=dict(valid=len(rows),first_failure=reasons,independent_nonlegacy=independent,detail=detail,
                reusable_valid=sum(bool(r["bindings"]) for r in rows),
                reusable_neural_correct=sum(bool(r["bindings"]) and
                    run(lib,r["text"],r["bindings"])[0] is None and
                    candidate.execute_batch([r])[0][0]==r["bytecode"] for r in rows))
    (HERE/"diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
