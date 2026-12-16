"""Desktop feasibility experiment only. Run with python probe.py (PyTorch + NumPy)."""
import numpy as np
import torch
from torch import nn

torch.manual_seed(336)
torch.set_num_threads(1)
# n = one already extracted operand. Input is a normalized clause.
groups = {
    'ADD': ('add sum combine', 'plus'),
    'SUB': ('subtract deduct', 'minus'),
    'MUL': ('multiply', 'times'),
    'DIV': ('divide', 'over'),
    'MOD': ('remainder modulo', 'mod'),
}
labels = list(groups) + ['RSUB','DOUBLE','REJECT']
train, test = [], []
for op,(verbs,infix) in groups.items():
    for v in verbs.split():
        link = {'ADD':'and','SUB':'and','MUL':'by','DIV':'by','MOD':'by'}[op]
        for line in [f'{v} n {link} n', f'{v} n', f'{v} n n', f'{v} two numbers']:
            train.append((line,op))
        if v == 'add':
            test.append(('add n to n',op))
        if op == 'MUL':
            test.append(('multiply n and n',op))
        if op=='SUB':
            train.append((f'{v} n from n','RSUB'))
            test.append((f'{v} n from result','RSUB'))
        if link=='by':
            train.append((f'{v} by n',op))
            test.append((f'{v} result by n',op))
    train.extend([(f'n {infix} n',op),(f'{infix} n',op)])
    test.append((f'result {infix} n',op))
train += [('double','DOUBLE'),('double n','DOUBLE'),('double result','DOUBLE'),
          ('n','REJECT'),('n n','REJECT'),('result','REJECT'),('two numbers','REJECT')]
vocab = sorted(set(' '.join(x for x,_ in train+test).split()))
def encode(rows):
    x = np.zeros((len(rows),4*len(vocab)),np.float32)
    for i,(s,_) in enumerate(rows):
        for j,w in enumerate(s.split()):
            x[i,j*len(vocab)+vocab.index(w)] = 1
    return x,np.array([labels.index(y) for _,y in rows])
x,y=map(torch.from_numpy,encode(train))
model=nn.Sequential(nn.Linear(x.size(1),24,bias=False),nn.ReLU(),nn.Linear(24,len(labels),bias=False))
opt=torch.optim.Adam(model.parameters(),lr=.025)
for _ in range(200):
    loss=nn.functional.cross_entropy(model(x),y)
    opt.zero_grad()
    loss.backward()
    opt.step()
def quantize(w):
    a=w.detach().numpy()
    return np.rint(a*(127/np.abs(a).max())).astype(np.int8)
a,b=map(quantize,model.parameters())
print('weights',a.shape,b.shape,a.nbytes+b.nbytes)
def evaluate(rows):
    features,truth=encode(rows)
    h=np.maximum(features.astype(np.int32)@a.T,0)
    scores=h@b.T
    pred=scores.argmax(1)
    print('correct',sum(pred==truth),'/',len(rows))
    for i in np.where(pred!=truth)[0]:
        print(rows[i],'=>',labels[pred[i]])
    return pred
print('training')
evaluate(train)
print('held out')
evaluate(test)
print('malformed')
evaluate([('add n minus n','REJECT'),('divide n by','REJECT'),('subtract from n','REJECT'),('multiply multiply n','REJECT')])
