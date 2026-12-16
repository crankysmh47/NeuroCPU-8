from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CLASSES = "ADD SUB RSUB MUL DIV MOD DOUBLE".split()
ops = [
    ("add", "and", "plus", "ADD"),
    ("subtract", "from", "minus", "SUB"),
    ("multiply", "by", "times", "MUL"),
    ("divide", "by", "over", "DIV"),
]
prefix = {f"{verb} n {link} n": "RSUB" if label == "SUB" else label
          for verb, link, _, label in ops}
infix = {f"n {word} n": label for _, _, word, label in ops}
infix["n mod n"] = "MOD"
other = {f"{verb} two numbers": label for verb, _, _, label in ops}
other.update({"add n": "ADD", "subtract n": "SUB", "multiply by n": "MUL",
              "divide by n": "DIV", "mod n": "MOD", "double the result": "DOUBLE"})
forms = prefix | infix | other
vocab = ["pad"] + sorted({word for form in forms for word in form.split()})
ids = {word: index for index, word in enumerate(vocab)}
seed = 336
torch.manual_seed(seed)
torch.set_num_threads(1)
tokens = np.zeros((len(forms), 4), dtype=np.int64)
x = np.zeros((len(forms), 4 * len(vocab)), dtype=np.float32)
for i, form in enumerate(forms):
    for j, word in enumerate(form.split()):
        tokens[i, j] = ids[word]
        x[i, j * len(vocab) + ids[word]] = 1
y = torch.tensor([CLASSES.index(label) for label in forms.values()])

def fit(rows):
    model = nn.Sequential(nn.Linear(x.shape[1], 24, bias=False),
                          nn.ReLU(), nn.Linear(24, 7, bias=False))
    optimizer = torch.optim.Adam(model.parameters(), lr=.025)
    inputs = torch.from_numpy(x[rows])
    for _ in range(180):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(inputs), y[rows]).backward()
        optimizer.step()
    matrices = [layer.weight.detach().numpy() for layer in (model[0], model[2])]
    maxima = [float(np.abs(matrix).max()) for matrix in matrices]
    if not all(maxima):
        raise ValueError("zero quantization scale")
    a, b = [np.clip(np.rint(matrix * (127 / m)), -127, 127).astype(np.int8)
            for matrix, m in zip(matrices, maxima)]
    scores = np.maximum(x.astype(np.int32) @ a.T, 0) @ b.T
    return a.T, b, scores, [m / 127 for m in maxima]

held = np.array([form in infix for form in forms])
_, _, scores, _ = fit(~held)
held_correct = int((scores[held].argmax(1) == y.numpy()[held]).sum())
a, b, scores, scales = fit(slice(None))
assert (scores.argmax(1) == y.numpy()).all()
assert (np.diff(np.sort(scores, axis=1)[:, -2:], axis=1) > 0).all()
out = ROOT / "generated"
out.mkdir(exist_ok=True)
header = """#pragma once
#include <stdint.h>
#ifdef __AVR__
#include <avr/pgmspace.h>
#define FLASH PROGMEM
#else
#define FLASH
#endif
"""
header += "enum { " + ", ".join("T_" + word.upper() for word in vocab) + " };\n"
header += "enum { " + ", ".join("C_" + label for label in CLASSES) + " };\n"
header += """#include "model_dims.h"
extern const int8_t weights_in[4 * VOCAB][HIDDEN] FLASH;
extern const int8_t weights_out[CLASSES][HIDDEN] FLASH;
extern const char vocabulary[VOCAB][9] FLASH;
void infer(const uint8_t tokens[4], int32_t scores[CLASSES]);
"""
(out / "model.h").write_text(header)
(out / "model_dims.h").write_text(f"#pragma once\n#define VOCAB {len(vocab)}\n#define HIDDEN 24\n#define CLASSES {len(CLASSES)}\n")
def array(name, dimensions, rows):
    formatted = ",\n".join("    {" + ", ".join(map(str, row)) + "}" for row in rows)
    return f"const int8_t {name}{dimensions} FLASH = {{\n{formatted}\n}};\n"
(out / "model.c").write_text('#include "model.h"\n' +
    array("weights_in", "[4 * VOCAB][HIDDEN]", a) +
    array("weights_out", "[CLASSES][HIDDEN]", b) +
    "const char vocabulary[VOCAB][9] FLASH = {" + ", ".join(map(json.dumps, vocab)) + "};\n")
(out / "vectors.json").write_text(json.dumps(dict(seed=seed, vocabulary=vocab,
    classes=CLASSES, scales=scales, shapes=[list(a.shape),list(b.shape)],
    held_out_correct=held_correct, held_out_total=int(held.sum()),
    vectors=[dict(form=form, label=label, tokens=t.tolist(), scores=s.tolist())
             for (form,label),t,s in zip(forms.items(),tokens,scores)]), indent=2) + "\n")
(out / "vectors.h").write_text("#pragma once\nstatic const struct { uint8_t tokens[4]; "
    "int32_t scores[7]; } vectors[] FLASH = {\n" + "".join(
    f"    {{{{{', '.join(map(str,t))}}}, {{{', '.join(map(str,s))}}}}},\n"
    for t,s in zip(tokens,scores)) + "};\n")
print(f"INT8 weights {a.nbytes + b.nbytes} bytes; supported {len(forms)}/{len(forms)}; "
      f"infix wording holdout {held_correct}/{held.sum()} before refit")
