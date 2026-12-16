"""Bit-exact integer GRU oracle and validation-only candidate selection."""
import json
import math

import numpy as np
import torch

from benchmark import HERE, baseline
from gru import GRU, encode_batch, evaluate, infer_float, load_rows

Q = 12                 # preactivation and output logit fractional bits
H = 7                  # recurrent Q7 units
LUT_FRAC = 5           # activation tables cover [-8,8] at 1/32 spacing
GRID = np.arange(-256,257,dtype=np.float64)/32
SIG = np.rint(128/(1+np.exp(-GRID))).astype(np.int64)
TANH = np.rint(128*np.tanh(GRID)).clip(-127,127).astype(np.int64)

def shift(x,n):
    # Round to nearest, exact halves toward positive infinity.
    return (x+(1<<(n-1))) >> n if n>0 else x << -n

def weight(tensor):
    x = tensor.detach().cpu().numpy().astype(np.float64)
    maximum = float(np.abs(x).max())
    fractional = math.floor(math.log2(127/maximum)) if maximum else 0
    return np.rint(x*(2.0**fractional)).clip(-127,127).astype(np.int8),fractional

class Fixed:
    def __init__(self,model):
        state = model.state_dict()
        self.embed,self.ef = weight(state["embedding.weight"])
        self.wi,self.wif = weight(state["gru.weight_ih_l0"])
        self.wh,self.whf = weight(state["gru.weight_hh_l0"])
        self.out,self.of = weight(state["output.weight"])
        self.bias = {name:np.rint(state[name].cpu().numpy().astype(np.float64)*(1<<Q)).astype(np.int32)
                     for name in ("gru.bias_ih_l0","gru.bias_hh_l0","output.bias")}

    def infer(self,texts,vocab,trace=False):
        x,n = encode_batch(texts,vocab)
        hidden = self.wh.shape[1]
        h = np.zeros((len(x),hidden),dtype=np.int64)
        wi, wh = self.wi.astype(np.int64), self.wh.astype(np.int64)
        steps = []
        for i in range(x.shape[1]):
            active = (i<n)[:,None]
            a = shift(self.embed[x[:,i]].astype(np.int64) @ wi.T,self.ef+self.wif-Q) + self.bias["gru.bias_ih_l0"]
            b = shift(h @ wh.T,H+self.whf-Q) + self.bias["gru.bias_hh_l0"]
            ar, az, an = np.split(a,3,axis=1)
            br, bz, bn = np.split(b,3,axis=1)
            r = SIG[np.clip(shift(ar+br,Q-LUT_FRAC),-256,256)+256]
            z = SIG[np.clip(shift(az+bz,Q-LUT_FRAC),-256,256)+256]
            v = TANH[np.clip(shift(an+shift(r*bn,H),Q-LUT_FRAC),-256,256)+256]
            h = np.where(active,shift((128-z)*v+z*h,H).clip(-127,127),h)
            if trace:
                steps.append(dict(reset=r.tolist(),update=z.tolist(),
                                  candidate=v.tolist(),hidden=h.tolist()))
        logits = shift(h @ self.out.astype(np.int64).T,H+self.of-Q) + self.bias["output.bias"]
        return (logits,steps) if trace else logits

    def export(self,path):
        # JSON arrays are the portable numerical contract. The two LUTs would
        # occupy 513 bytes each in an MCU implementation (uint8 and int8).
        data = dict(formats=dict(activation_q=Q,hidden_q=H,lut_fraction=LUT_FRAC,
                                 embedding_q=self.ef,input_weights_q=self.wif,
                                 recurrent_weights_q=self.whf,output_weights_q=self.of),
                    embedding=self.embed.tolist(), input_weights=self.wi.tolist(),
                    recurrent_weights=self.wh.tolist(), output_weights=self.out.tolist(),
                    biases={key:value.tolist() for key,value in self.bias.items()},
                    sigmoid=SIG.tolist(),tanh=TANH.tolist())
        path.write_text(json.dumps(data,separators=(",",":"))+"\n")
        return sum(matrix.nbytes for matrix in (self.embed,self.wi,self.wh,self.out)) + \
               sum(value.nbytes for value in self.bias.values()) + len(SIG)+len(TANH)

def gate_check(model,vocab):
    texts = ["add @ and @","divide @ into @","double the result"]
    source,n = encode_batch(texts,vocab)
    with torch.inference_mode():
        state = model.state_dict()
        embedded = model.embedding(torch.tensor(source))
        h = torch.zeros(len(texts),model.gru.hidden_size)
        for i in range(source.shape[1]):
            b = torch.nn.functional.linear(h,state["gru.weight_hh_l0"],state["gru.bias_hh_l0"])
            a = torch.nn.functional.linear(embedded[:,i],state["gru.weight_ih_l0"],state["gru.bias_ih_l0"])
            ar,az,an = a.chunk(3,dim=1)
            br,bz,bn = b.chunk(3,dim=1)
            r,z = (ar+br).sigmoid(),(az+bz).sigmoid()
            new = (an+r*bn).tanh()
            h = torch.where(torch.tensor(i<n)[:,None],(1-z)*new+z*h,h)
        explicit = model.output(h)
        fused = model(torch.tensor(source),torch.tensor(n))
        delta = (explicit-fused).abs().max().item()
        assert delta < 1e-5
        return delta

def aggregate(verdict):
    groups = verdict["groups"].values()
    keys = ("total","valid","exact","execution","silent_wrong","wrong_result","unsafe_accept")
    totals = {k:sum(g[k] for g in groups) for k in keys}
    totals["invalid"] = totals["total"]-totals["valid"]
    totals["invalid_rejected"] = totals["invalid"]-totals["unsafe_accept"]
    return totals

def pick(verdicts):
    # Safety first: prefer configurations with the fewest invalid accepts or
    # wrong bytecode that silently returns a number. Then maximize exact
    # bytecode. A rejected valid instruction loses coverage.
    return min(verdicts,key=lambda item:(
        item[1]["unsafe_accept"]+item[1]["silent_wrong"],-item[1]["exact"],item[0]))

def main():
    rows = load_rows()
    validation = [r for r in rows if r["split"]=="validation"]
    test = [r for r in rows if r["split"]=="test"]
    lib = baseline()
    decisions, candidates = {},{}
    for file in sorted((HERE/"checkpoints").glob("*.pt")):
        saved = torch.load(file,map_location="cpu",weights_only=True)
        vocab = saved["vocab"]
        model = GRU(len(vocab),*saved["config"])
        model.load_state_dict(saved["state"])
        model.eval()
        float_infer = lambda text: infer_float(model,text,vocab)
        fixed = Fixed(model)
        integer_infer = lambda text: fixed.infer(text,vocab)
        configs = [(margin,aggregate(evaluate(validation,integer_infer,vocab,lib,margin)))
                   for margin in [0,1024,2048,4096,6144,8192,12288,16384,32768,65536]]
        margin,totals = pick(configs)
        key = file.stem
        decisions[key] = dict(float_validation=aggregate(evaluate(validation,float_infer,vocab,lib)),
                              int8_validation=configs[0][1], margin=margin, selected_validation=totals,
                              sweep=configs, pytorch_gate_max_error=gate_check(model,vocab))
        candidates[key]=(model,fixed,vocab)
    # Both sizes are compared on validation at zero margin, then the chosen
    # model receives its independently selected rejection margin.
    name = min(decisions,key=lambda k:(
        -(decisions[k]["int8_validation"]["exact"]-
          decisions[k]["int8_validation"]["unsafe_accept"]-
          decisions[k]["int8_validation"]["silent_wrong"]),
        sum(p.numel() for p in candidates[k][0].parameters())))
    model,fixed,vocab = candidates[name]
    margin = decisions[name]["margin"]
    result = dict(selection=decisions,selected=name,margin_q12=margin,
                  estimated_model_bytes=fixed.export(HERE/"int8-model.json"))
    # No tuning after reading the final outcomes.
    result["test_float_zero_margin"] = evaluate(test,lambda t:infer_float(model,t,vocab),vocab,lib)
    result["test_integer_zero_margin"] = evaluate(test,lambda t:fixed.infer(t,vocab),vocab,lib)
    result["test_integer_validation_margin"] = evaluate(test,lambda t:fixed.infer(t,vocab),vocab,lib,margin)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    texts = ["add @ and @","take @ away from @","divide @ into @","double the result",
             "not multiply @ by @","what is @ less than @","find the sum of @ and @",
             "finds the sum of two numbers"]
    scores,trace = fixed.infer(texts,vocab,trace=True)
    (HERE/"int8-vectors.json").write_text(json.dumps(dict(texts=texts,scores=scores.tolist(),
                                                         trace=trace),separators=(",",":"))+"\n")
    print("Selected",name, "validation Q12 margin",margin,"estimated neural bytes",result["estimated_model_bytes"])
    for key,value in result.items():
        if key.startswith("test_"):
            print(key,aggregate(value), "semantic", value["semantic"]["correct"],"/",value["semantic"]["valid"],
                  "V1 path",value["v1_path"])

if __name__=="__main__":
    torch.set_num_threads(2)
    main()
