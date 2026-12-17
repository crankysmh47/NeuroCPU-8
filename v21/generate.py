"""Resumable local generation. The server must be a loopback ninfer instance."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parent
MODEL="qwen3.8-27b"
OPERATIONS={
 "ADD":"p+q","SUB":"p-q","RSUB":"q-p","MUL":"p*q","DIV":"p/q",
 "RDIV":"q/p","MOD":"p mod q","RMOD":"q mod p",
 "DOUBLE":"twice the previous result","TRIPLE":"three times the previous result",
 "HALF":"half the previous result","REJECT":"ambiguous or malformed arithmetic with no unique meaning"}
STYLES=["student questions","short spoken requests","formal mathematical prose",
        "imperative sentences","informal classroom instructions","natural word-order variants",
        "passive voice and nominalizations","terse calculator queries"]
PORT=18291

def request(prompt,seed,max_tokens=1500):
    payload=dict(model=MODEL,messages=[dict(role="user",content=prompt)],seed=seed,
                 max_tokens=max_tokens,temperature=.65)
    start=time.monotonic()
    with urlopen(Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                         json.dumps(payload).encode(),{"Content-Type":"application/json"}),timeout=180) as f:
        body=json.load(f)
    return body["choices"][0]["message"]["content"],body.get("usage",{}),time.monotonic()-start

def batch(task):
    index,label=task
    style=STYLES[(index//len(OPERATIONS))%len(STYLES)]
    prefix="Use the literal words p and q, each exactly once, p must appear first."
    if label in ("DOUBLE","TRIPLE","HALF"):
        prefix="No variables or numbers. Refer to an already computed answer."
    prompt=f"""Generate 36 distinct short English arithmetic clauses in the style of {style}.
Every clause must mean exactly {OPERATIONS[label]}. {prefix}
For division use integer calculator division; for remainder explicitly request remainder.
Avoid ambiguous difference between, multiple operations, filler-only variants and spelling variants.
Only lowercase letters and spaces. Max 72 characters. No numbering or punctuation.
One clause per line. Output just the clauses."""
    if index>=120:
        reverse_examples={
            "RSUB":"take p away from q; p less than q; with p removed what remains of q",
            "RDIV":"use p as the divisor for q; how many groups of p fit into q; divide p into q",
            "RMOD":"with groups of size p what is left from q; using p as modulus find the remainder of q",
            "REJECT":"add p or q; subtract p from q and also divide them; do not add p and q"}
        prompt+=f"\nExamples of the required operand order: {reverse_examples[label]}. " \
                "Every line must begin with words involving p or mention p before q. " \
                "Keep the operand roles identical to the examples. Do not write expressions using symbols."
    raw,usage,seconds=request(prompt,10000+index)
    candidates=[]
    for line in raw.splitlines():
        line=" ".join(line.strip().lower().split())
        if not re.fullmatch("[a-z ]{3,72}",line):
            continue
        words=line.split()
        if label in ("DOUBLE","TRIPLE","HALF"):
            if "p" in words or "q" in words: continue
        elif words.count("p")!=1 or words.count("q")!=1 or words.index("p")>words.index("q"):
            continue
        if label!="REJECT" and (set(words)&{"not","never","or","instead","either","absolute"}
                                or "difference between" in line):
            continue
        if line not in candidates: candidates.append(line)
    # Blind semantic re-labeling, with independent asymmetric numerical probes.
    # Drop disagreements and formatting errors rather than guessing.
    verified=[]
    check_seconds=0
    if candidates:
        choices="ADD p+q; SUB p-q; RSUB q-p; MUL p*q; DIV p/q; RDIV q/p; MOD p mod q; RMOD q mod p; DOUBLE twice previous answer; TRIPLE three times previous answer; HALF half previous answer; REJECT unclear or invalid."
        numbered="\n".join(f"{i} {x}" for i,x in enumerate(candidates))
        check=f"""Classify each mathematical clause independently. Choose exactly one label:
{choices}
Operands p and q are signed integers. Check direction mentally with p=19 q=6 and p=4 q=15.
If ambiguous or extra unfinished operation, choose REJECT. Do not infer unstated operations.
Output one line per input in format index label. No commentary.
{numbered}"""
        review,review_usage,check_seconds=request(check,20000+index,800)
        seen={}
        for i,l in re.findall(r"(?m)^\s*(\d+)\s*[:.) -]?\s+([A-Z]+)\s*$",review):
            i=int(i)
            seen[i]=l if i not in seen else "DUPLICATE"
        verified=[line for i,line in enumerate(candidates) if seen.get(i)==label]
    else:
        review,review_usage="",{}
    return dict(index=index,label=label,style=style,raw=raw,review=review,usage=usage,
                review_usage=review_usage,seconds=seconds+check_seconds,
                format_pass=len(candidates),verified=verified)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batches",type=int,default=24)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    file=ROOT/"generation.jsonl"
    old=[json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []
    done={x["index"] for x in old}
    accepted={(x["label"],s) for x in old for s in x["verified"]}
    targeted=("RSUB","RDIV","RMOD","REJECT")
    tasks=[(i,list(OPERATIONS)[i%len(OPERATIONS)] if i<120 else targeted[i%len(targeted)])
           for i in range(args.batches) if i not in done]
    start=time.monotonic()
    initial=len(accepted)
    with ThreadPoolExecutor(args.workers) as executor,file.open("a",encoding="ascii",buffering=1) as output:
        def retry(task):
            for _ in range(2):
                try: return batch(task)
                except (OSError,ValueError,KeyError) as e: print(task,type(e).__name__,flush=True)
            return None
        for result in executor.map(retry,tasks):
            if result is None: continue
            output.write(json.dumps(result)+"\n")
            accepted.update((result["label"],s) for s in result["verified"])
            minutes=(time.monotonic()-start)/60
            print(f'{result["index"]} {result["label"]}: {len(result["verified"])}/{result["format_pass"]}; '
                  f'{len(accepted)} unique; {(len(accepted)-initial)/max(minutes,.001):.1f}/min',flush=True)

if __name__=="__main__":
    main()
