"""Word, character and bounded greedy subword sequences."""
from collections import Counter,defaultdict
import math
import string

import numpy as np
import torch
from torch import nn

from bench import HERE
from benchmark import CLASSES
from fixed import Fixed, H, Q, LUT_FRAC, SIG, TANH, shift

BASE=["<pad>","<unk>","@a","@b"," "]+list(string.ascii_lowercase)
OPERATIONS="ADD SUB MUL DIV MOD DOUBLE TRIPLE HALF REJECT".split()
OP_INDEX=[OPERATIONS.index(l[1:] if l in ("RSUB","RDIV","RMOD") else l) for l in CLASSES]
DIRECTION=[int(l in ("RSUB","RDIV","RMOD")) for l in CLASSES]
BRANCH=[l in ("SUB","RSUB","DIV","RDIV","MOD","RMOD") for l in CLASSES]
WIDTH=95

class Tokenizer:
    def __init__(self,kind,tokens):
        self.kind=kind
        self.tokens=tokens
        self.ids={token:i for i,token in enumerate(tokens)}
        self.prefix=defaultdict(list)
        if kind=="subword":
            for token in tokens:
                if len(token)>1 and token.isalpha():
                    self.prefix[token[0]].append(token)
            for bag in self.prefix.values():
                bag.sort(key=lambda token:(-len(token),token))

    def encode(self,text):
        if self.kind=="word":
            return [self.ids.get(w,1) for w in text.split()] or [1]
        out=[]
        for i,w in enumerate(text.split()):
            if i:
                out.append(self.ids[" "])
            if w in ("@a","@b"):
                out.append(self.ids[w])
                continue
            pos=0
            while pos<len(w):
                match=next((t for t in self.prefix.get(w[pos],()) if w.startswith(t,pos)),w[pos])
                out.append(self.ids.get(match,1))
                pos+=len(match)
        return out or [1]

    def batch(self,phrases):
        sequences=[self.encode(t) for t in phrases]
        assert all(len(s)<=WIDTH for s in sequences)
        n=np.asarray([len(s) for s in sequences],dtype=np.int64)
        x=np.zeros((len(n),max(n,default=1)),dtype=np.int64)
        for row,s in zip(x,sequences):
            row[:len(s)]=s
        return x,n

def fit_tokenizer(data,kind,size):
    if kind=="char":
        return Tokenizer(kind,BASE)
    counts=Counter(w for text,_,_ in data for w in text.split())
    if kind=="word":
        by_label=defaultdict(Counter)
        for text,label,source in data:
            by_label[label].update(set(text.split()))
        importance=Counter()
        for label,items in by_label.items():
            for w,n in items.items():
                importance[w]+=math.sqrt(n/max(1,sum(items.values())))
        head=["<pad>","<unk>","@a","@b"]
        ranked=sorted((w for w in counts if w not in head),
                      key=lambda w:(-importance[w],-counts[w],w))
        return Tokenizer(kind,(head+ranked)[:size])
    gains=Counter()
    for w,n in counts.items():
        if not w.isalpha(): continue
        for t in {w[i:j] for i in range(len(w)) for j in range(i+2,min(len(w),i+8)+1)}:
            gains[t]+=(len(t)-1)*(1+math.log1p(n))
    suffix=sorted(gains,key=lambda t:(-gains[t],t))
    return Tokenizer(kind,(BASE+suffix)[:size])

class Model(nn.Module):
    def __init__(self,count,embedding,hidden,factorized):
        super().__init__()
        self.embedding=nn.Embedding(count,embedding,padding_idx=0)
        self.gru=nn.GRU(embedding,hidden,batch_first=True)
        self.factorized=factorized
        self.output=nn.Linear(hidden,11 if factorized else 12)

    def forward(self,x,n):
        hidden,_=self.gru(self.embedding(x))
        return self.output(hidden[torch.arange(len(x),device=x.device),n-1])

def combined(logits,factorized):
    if not factorized:
        return logits
    directional=logits[:,9:]
    penalty=directional-directional.max(axis=1,keepdims=True)
    return logits[:,OP_INDEX]+penalty[:,DIRECTION]*np.asarray(BRANCH)

def infer_float(model,tokenizer,texts):
    x,n=tokenizer.batch(texts)
    device=next(model.parameters()).device
    with torch.inference_mode():
        y=model(torch.as_tensor(x,device=device),torch.as_tensor(n,device=device))
    return combined(y.cpu().numpy(),model.factorized)

def fixed_scores(fixed,tokenizer,factorized,texts):
    x,n=tokenizer.batch(texts)
    h=np.zeros((len(x),fixed.wh.shape[1]),dtype=np.int64)
    wi,wh=fixed.wi.astype(np.int64),fixed.wh.astype(np.int64)
    for i in range(x.shape[1]):
        a=shift(fixed.embed[x[:,i]].astype(np.int64)@wi.T,fixed.ef+fixed.wif-Q)+fixed.bias["gru.bias_ih_l0"]
        b=shift(h@wh.T,H+fixed.whf-Q)+fixed.bias["gru.bias_hh_l0"]
        ar,az,an=np.split(a,3,axis=1)
        br,bz,bn=np.split(b,3,axis=1)
        r=SIG[np.clip(shift(ar+br,Q-LUT_FRAC),-256,256)+256]
        z=SIG[np.clip(shift(az+bz,Q-LUT_FRAC),-256,256)+256]
        v=TANH[np.clip(shift(an+shift(r*bn,H),Q-LUT_FRAC),-256,256)+256]
        h=np.where((i<n)[:,None],shift((128-z)*v+z*h,H).clip(-127,127),h)
    logits=shift(h@fixed.out.astype(np.int64).T,H+fixed.of-Q)+fixed.bias["output.bias"]
    return combined(logits,factorized)

def costs(model,tokenizer,texts):
    steps=[len(tokenizer.encode(t)) for t in texts]
    hidden=model.gru.hidden_size
    emb=model.embedding.embedding_dim
    weights=sum(p.numel() for n,p in model.named_parameters() if "bias" not in n)
    bias=sum(p.numel() for n,p in model.named_parameters() if "bias" in n)
    lookup=sum(len(x)+1 for x in tokenizer.tokens)+2*len(tokenizer.tokens) if tokenizer.kind!="char" else 0
    return dict(params=weights+bias,neural_bytes=weights+4*bias+1026,lookup_bytes=lookup,
                mean_steps=float(np.mean(steps)),p95_steps=float(np.percentile(steps,95)),max_steps=max(steps),
                mac_per_step=3*hidden*(emb+hidden),
                streaming_state_bytes=2*hidden+emb+4*model.output.out_features,
                normalized_editor_workspace_bytes=96)
