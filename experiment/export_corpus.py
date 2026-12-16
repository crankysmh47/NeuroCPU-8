"""Export the training clauses with independently lowered executable fixtures."""
import gzip
import hashlib
import json
from collections import Counter

from benchmark import HERE, OPS, UNARY, case
from gru import load_rows,training_data

def export():
    rows,forms,excluded = training_data(load_rows())
    path = HERE.parent/"tools-local"/"gru-training.jsonl.gz"
    digest = hashlib.sha256()
    counts = Counter()
    with path.open("wb") as file, gzip.GzipFile(fileobj=file,mode="wb",mtime=0,filename="") as stream:
        for sample in rows:
            text,label,surface,family,x,y = sample
            if label == "REJECT":
                record = case("train","negative",family,surface)
            elif "two numbers" in surface:
                assert label in OPS
                record = case("train","reusable",family,"make a program that "+surface,(label,),(x,y),reusable=True)
            elif text.count("@") == 2:
                assert label in OPS
                record = case("train","binary",family,surface,(label,),(x,y))
            else:
                assert label in UNARY or label in ("ADD","SUB","MUL","DIV","MOD")
                record = case("train","continuation",family,"add "+str(y)+" and 0 then "+surface,
                              ("ADD",label),(y,0),(x,))
            record["clause"] = surface
            record["input"] = text
            record["target"] = label
            counts[record["group"]] += 1
            encoded = (json.dumps(record,sort_keys=True)+"\n").encode()
            digest.update(encoded)
            stream.write(encoded)
    print(json.dumps(dict(counts=counts,unique_families=len(forms),excluded=excluded,
                          sha256_uncompressed=digest.hexdigest()),indent=2))

if __name__ == "__main__":
    export()
