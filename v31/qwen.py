"""Resumable, local-only NInfer curriculum generation."""
from concurrent.futures import ThreadPoolExecutor
import json,re,time,sys,argparse
from bench import ROOT,HERE
sys.path.insert(0,str(ROOT/"v21"))
from generate import request,batch

TOPICS=("grammar and prepositions in classroom arithmetic",
        "precise definitions of sums differences products integer quotient divisor remainder",
        "mathematical synonyms and explanations of equal expressions",
        "operand identity and direction in subtraction division and modulo",
        "sequencing and referring to a preceding calculated value",
        "reusable programs taking first and second input values")
def job(i):
    if i%4==3:
        tag=("RSUB","RDIV","RMOD","REJECT")[(i//4)%4]
        return dict(kind="labeled",**batch((3000+i,tag)))
    topic=TOPICS[(i//4+i%4)%len(TOPICS)]
    prompt=("Write 68 distinctly phrased short English examples that teach "+topic+
            ". These are declarative text for masked language modeling. Use lowercase ASCII letters and spaces, "
            "no digits, no numbering, one sentence per line, at most 100 characters. "
            "Use natural language and precise integer mathematics; avoid trivial filler variants.")
    raw,usage,seconds=request(prompt,31000+i,1600)
    lines=[" ".join(s.strip().lower().split()) for s in raw.splitlines()]
    valid=sorted({s for s in lines if re.fullmatch("[a-z ]{12,100}",s) and 4<=len(s.split())<=20})
    return dict(index=i,kind="prose",topic=topic,raw=raw,verified=valid,seconds=seconds,usage=usage)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batches",type=int,default=128)
    args=p.parse_args()
    dst=HERE/"qwen.jsonl"
    records=[json.loads(l) for l in dst.read_text().splitlines()] if dst.exists() else []
    done={r["index"] for r in records}
    unique={s for r in records for s in r["verified"]}
    def retry(i):
        for _ in range(3):
            try:
                row=job(i)
                row["index"]=i
                return row
            except (OSError,ValueError,KeyError) as error:
                print(i,type(error).__name__,flush=True)
                time.sleep(1)
    begin=time.monotonic()
    with ThreadPoolExecutor(2) as executor,dst.open("a",encoding="ascii",buffering=1) as out:
        for row in executor.map(retry,[i for i in range(args.batches) if i not in done]):
            if not row: continue
            out.write(json.dumps(row)+"\n")
            unique.update(row["verified"])
            print(row["index"],row["kind"],len(row["verified"]),len(unique),round(time.monotonic()-begin,1),flush=True)
if __name__=="__main__": main()
