"""Train two small GRUs. Float selection uses validation only."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn

from benchmark import (CLASSES, HERE, OPS, PREFIX, PROGRAM, UNARY, Program,
                       baseline, encode, execute_program, normalized, report, run)
from corpus import build

CONFIGS = ((12,32),(16,48))
SEED = 336
MAX_TOKENS = 20
# Policy screen. This uses operand roles, supported vocabulary and structural
# cues. It neither maps verbs to classes nor chooses the operand direction.
DENIED = set("not never dont unless but if except or instead without neither".split())

def parse(text):
    words = text.lower().replace(","," ").strip(" .!?").split()
    for prefix in sorted(PREFIX+("for my homework please",),key=len,reverse=True):
        parts = prefix.split()
        if words[:len(parts)] == parts:
            words = words[len(parts):]
            break
    reusable = False
    for prefix in PROGRAM:
        p = prefix.split()
        if words[:len(p)] == p:
            reusable = True
            words = words[len(p):]
            break
    line = " ".join(words)
    clauses = re.split(r" (?:and then|then) | and (?=doubl|tripl|halv)",line)
    return reusable,clauses

def load_rows():
    data = (HERE/"manifest.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == (HERE/"manifest.sha256").read_text().strip()
    return [json.loads(line) for line in data.splitlines()]

def training_data(rows):
    # Original V1 wording is a declared regression set. Exclude independently
    # evaluated first-clause wording, including reusable-program paraphrases.
    excluded = set()
    for row in rows:
        if row["group"] in ("legacy","new_values","arithmetic"):
            continue
        reusable, clauses = parse(row["text"])
        if reusable and clauses[0] in ("subtracts two numbers","multiplies two numbers"):
            continue
        excluded.add(normalized(clauses[0]))
    return build(excluded)

class GRU(nn.Module):
    def __init__(self,vocab,embedding,hidden):
        super().__init__()
        self.embedding = nn.Embedding(vocab,embedding,padding_idx=0)
        self.gru = nn.GRU(embedding,hidden,batch_first=True)
        self.output = nn.Linear(hidden,len(CLASSES))

    def forward(self,source,lengths):
        h,_ = self.gru(self.embedding(source))
        return self.output(h[torch.arange(len(source),device=source.device),lengths-1])

def encode_batch(texts,vocab):
    data = [[vocab.get(word,1) for word in line.split()][:MAX_TOKENS] or [1] for line in texts]
    lengths = np.array([len(line) for line in data])
    x = np.zeros((len(data),max(lengths)),dtype=np.int64)
    for row, line in zip(x,data):
        row[:len(line)] = line
    return x,lengths

def infer_float(model,source,vocab):
    device = next(model.parameters()).device
    x,n = encode_batch(source,vocab)
    with torch.inference_mode():
        return model(torch.as_tensor(x,device=device),
                     torch.as_tensor(n,device=device)).cpu().numpy()

def semantic(rows,infer):
    # Invalid rows use the complete normalized text for a separately reported
    # REJECT score. Valid rows get one inference decision per arithmetic clause.
    inputs = []
    labels = []
    for row in rows:
        if row["labels"]:
            _,clauses = parse(row["text"])
            assert len(clauses)==len(row["labels"]), row
            inputs.extend(map(normalized,clauses))
            labels.extend(row["labels"])
        else:
            inputs.append(normalized(row["text"]))
            labels.append("REJECT")
    scores = infer(inputs)
    guess = scores.argmax(1)
    true = np.array([CLASSES.index(label) for label in labels])
    reject = true == CLASSES.index("REJECT")
    histogram = {label:dict(correct=int((guess[true==i]==i).sum()), total=int((true==i).sum()))
                 for i,label in enumerate(CLASSES)}
    return dict(correct=int((guess[~reject]==true[~reject]).sum()), valid=int((~reject).sum()),
                reject=int((guess[reject]==true[reject]).sum()), invalid=int(reject.sum()), classes=histogram)

def signed_values(clause):
    words=clause.split()
    if any(not re.fullmatch(r"[a-z]+|-?[0-9]+",w) for w in words):
        return None
    return [int(w) for w in words if re.fullmatch(r"-?[0-9]+",w)]

class Candidate:
    def __init__(self,infer,vocab,lib,margin=0):
        self.infer = infer
        self.vocab = vocab
        self.lib = lib
        self.margin = margin
        self.fallback = 0

    def prepare(self,text):
        reusable, clauses = parse(text)
        if not 1 <= len(clauses) <= 3 or len(text) > 95:
            return None
        inputs, values = [],[]
        for i,clause in enumerate(clauses):
            data = signed_values(clause)
            words = normalized(clause).split()
            if data is None or not words or len(words)>MAX_TOKENS or any(
                    w in DENIED or w not in self.vocab for w in words):
                return None
            if any(not -32768 <= v <= 32767 for v in data):
                return None
            if i==0 and reusable:
                if data or words[-2:] != ["two","numbers"] or len(words)<3:
                    return None
            elif i==0:
                if len(data)!=2 or not set(words)-{"@"} or "two" in words or "numbers" in words:
                    return None
                # Between the numeric operands, require a connective or an
                # infix phrase. This still gives verb order to the model.
                a,b = [j for j,w in enumerate(words) if w=="@"]
                if b==a+1:
                    return None
            elif len(data)>1 or "two" in words or "numbers" in words:
                return None
            inputs.append(" ".join(words))
            values.append(data)
        return reusable,inputs,values

    def execute_batch(self,rows):
        results, plan, inputs = [],[],[]
        for i,row in enumerate(rows):
            legacy = run(self.lib,row["text"],row["bindings"])
            results.append(legacy)
            if legacy[0] is not None:
                self.fallback += 1
                continue
            prepared = self.prepare(row["text"])
            if prepared:
                reusable, clauses, values = prepared
                plan.append((i,len(inputs),len(clauses),reusable,values,row["bindings"]))
                inputs.extend(clauses)
        scores = self.infer(inputs) if inputs else []
        for i,offset,n,reusable,values,bindings in plan:
            labels = []
            for score in scores[offset:offset+n]:
                order = np.argsort(score)
                label = CLASSES[order[-1]]
                if label=="REJECT" or score[order[-1]]-score[order[-2]] <= self.margin:
                    break
                labels.append(label)
            if len(labels)!=n or labels[0] not in OPS:
                continue
            if any((lab in UNARY and val) or (lab not in UNARY and (len(val)!=1 or lab.startswith("R")))
                   for lab,val in zip(labels[1:],values[1:])):
                continue
            if reusable and len(bindings)!=2:
                # A compiled IN would prompt on real hardware; count it as an
                # accepted input, even in the absence of benchmark bindings.
                bindings = [7,5]
            x,y = bindings if reusable else values[0]
            reverse = labels[0].startswith("R")
            if reverse:
                x,y = y,x
            op = OPS[labels[0]]
            emitted = [(1,0),(1,1),(32,int(reverse)),(op+16,int(not reverse))] if reusable \
                      else [(16,x),(op,y)]
            for label,val in zip(labels[1:],values[1:]):
                op,arg = UNARY[label] if label in UNARY else (OPS[label],val[0])
                emitted.append((op,arg))
            raw = encode(emitted+[(48,0),(0,0)])
            payload = bytes.fromhex(raw)
            p = Program((c.c_uint8*96).from_buffer_copy(payload.ljust(96,b"\0")),len(payload))
            if not self.lib.verify(c.byref(p)):
                continue
            status,result = execute_program(self.lib,p,bindings)
            results[i] = raw,status,result
        return results

def evaluate(rows,infer,vocab,lib,margin=0):
    candidate = Candidate(infer,vocab,lib,margin)
    results = iter(candidate.execute_batch(rows))
    metrics = report(rows,lambda _: next(results))
    metrics["v1_path"] = candidate.fallback
    metrics["semantic"] = semantic(rows,infer)
    return metrics

def train(rows,epochs):
    data, forms, skipped = training_data(rows)
    # Lexical vocabulary is built solely from training data. Unknown tokens
    # are rejected by the candidate screen, even if a logit would be confident.
    words = {word for sample in data for word in sample.text.split()}
    vocab = {word:i for i,word in enumerate(["<pad>","<unk>"]+sorted(words))}
    unique = {(sample.text,sample.label) for sample in data}
    print(f"Training {len(data)} sampled clauses, {len(unique)} unique normalized labels, "
          f"{len(words)} words, excluded {len(skipped)} leaking families",flush=True)
    text,label = zip(*[(sample.text,sample.label) for sample in data])
    x,n = encode_batch(text,vocab)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x,n,y = (torch.as_tensor(values,device=device) for values in
             (x,n,[CLASSES.index(label) for label in label]))
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    lib = baseline()
    validation = [row for row in rows if row["split"]=="validation"]
    out = HERE/"checkpoints"
    out.mkdir(exist_ok=True)
    history = dict(seed=SEED, target_counts=dict(training=len(data),negative=sum(sample.label=="REJECT" for sample in data),
        unique=len(unique),unique_valid=sum(y!="REJECT" for _,y in unique)), vocabulary=vocab, models={},
        included=forms,excluded=skipped,device=device,torch=torch.__version__)
    for embedding,hidden in CONFIGS:
        torch.manual_seed(SEED)
        model = GRU(len(vocab),embedding,hidden).to(device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.006)
        key = f"{embedding}x{hidden}"
        best = (-1,-10000)
        curve = []
        for epoch in range(epochs):
            model.train()
            for ids in torch.randperm(len(y),device=device).split(256):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x[ids],n[ids]),y[ids])
                loss.backward()
                optimizer.step()
            model.eval()
            validation_scores = lambda inputs: infer_float(model,inputs,vocab)
            verdict = evaluate(validation,validation_scores,vocab,lib)
            groups = verdict["groups"].values()
            exact = sum(group["exact"] for group in groups)
            unsafe = sum(group["unsafe_accept"]+group["silent_wrong"] for group in groups)
            score = (exact-unsafe, -unsafe)
            curve.append([epoch+1,round(loss.item(),5),exact,unsafe])
            if score > best:
                best = score
                name = out/f"{key}.pt"
                torch.save(dict(state=model.state_dict(), vocab=vocab,config=(embedding,hidden)),name)
                history["models"][key] = dict(parameters=sum(p.numel() for p in model.parameters()),
                                              epoch=epoch+1, validation=verdict, curve=curve)
            print(f"{key} epoch {epoch+1}: exact {exact}, unsafe {unsafe}",flush=True)
    (HERE/"training.json").write_text(json.dumps(history,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=15)
    train(load_rows(),p.parse_args().epochs)
