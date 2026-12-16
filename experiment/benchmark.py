"""Frozen English benchmark. The bytecode oracle does not import a parser or model."""
import argparse
import ctypes as c
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CLASSES = "ADD SUB RSUB MUL DIV RDIV MOD RMOD DOUBLE TRIPLE HALF REJECT".split()
OPS = dict(ADD=17, SUB=18, RSUB=18, MUL=19, DIV=20, RDIV=20, MOD=21, RMOD=21)
UNARY = dict(DOUBLE=(19,2), TRIPLE=(19,3), HALF=(20,2))
TOKENS = re.compile(r"-?[0-9]+|[a-z]+|[^\s]", re.ASCII)
PREFIX = ("please", "for my homework", "please for my homework")
PROGRAM = ("make a program that", "i need a program that")
SEED = 813
# Families here are authored independently of the training corpus.
VALIDATION = {
    "ADD": ["compute the sum of {x} and {y}", "combine {x} with {y}"],
    "SUB": ["what is {x} minus {y}", "deduct {y} from {x}~"],
    "RSUB": ["take {x} away from {y}"],
    "MUL": ["calculate the product of {x} and {y}"],
    "DIV": ["compute {x} divided by {y}"],
    "RDIV": ["divide {x} into {y}"],
    "MOD": ["get the remainder of {x} divided by {y}"],
    "RMOD": ["what remains when {x} goes into {y}"],
}
FINAL = {
    "ADD": ["find the sum of {x} and {y}", "what do you get when you add {x} and {y}",
            "increase {x} by {y}", "what is the total of {x} and {y}",
            "what is {x} added to {y}"],
    "SUB": ["decrease {x} by {y}", "find the difference of {x} minus {y}"],
    "RSUB": ["what is {x} less than {y}", "remove {x} from {y}"],
    "MUL": ["find the product of {x} and {y}", "what do you get if you multiply {x} by {y}",
            "what is {x} multiplied by {y}"],
    "DIV": ["what is the quotient of {x} and {y}", "how much is {x} divided by {y}"],
    "RDIV": ["how many times does {x} go into {y}"],
    "MOD": ["find the remainder when {x} is divided by {y}",
            "after dividing {x} by {y} what remains"],
    "RMOD": ["what is left after {x} goes into {y}"],
}
LEGACY = dict(ADD=["add {x} and {y}","{x} plus {y}"], SUB=["{x} minus {y}"],
              RSUB=["subtract {x} from {y}"], MUL=["multiply {x} by {y}","{x} times {y}"],
              DIV=["divide {x} by {y}","{x} over {y}"], MOD=["{x} mod {y}"])
REST = dict(ADD="add {x}", SUB="subtract {x}", MUL="multiply by {x}", DIV="divide by {x}",
            MOD="mod {x}", DOUBLE="double the result", TRIPLE="triple the result",
            HALF="halve the answer")
INVALID = {
    "invalid": [
        "add {x} and {y} and {z}", "add {x} and then {y}", "increase by {x} {y}",
        "subtract {x} from", "{x} {y} times", "find sum product of {x} and {y}",
        "multiply {x} by {y} divide", "find the sum of {x} or {y}",
        "add and subtract {x} and {y}", "find the difference between {x} and {y}",
        "multiply {x} by {y} then then add {z}", "add a and {x}",
        "make a program that adds {x} two numbers", "divide {x} by {y} if {z}",
        "sum of {x} and {y} then multiply by {z} and add 1 and subtract 3",
        "add {x} to {y} or multiply", "halve {x} or triple {y}",
        "decrease {x} by {y} increase", "find the remainder when {x} {y}",
        "find the sum of two numbers", "sum {x} and {y} and add",
    ],
    "negated": ["do not add {x} and {y}", "never divide {x} by {y}", "add {x} but not {y}",
                "multiply {x} by {y} then do not add {z}", "dont increase {x} by {y}",
                "add {x} and {y} unless {z}", "never take {x} from {y}"],
    "unsupported": ["square {x}", "raise {x} to the power {y}", "shift {x} by {y}",
                    "square root of {x}", "find the maximum of {x} and {y}",
                    "what is the logarithm of {x}", "average {x} and {y}"],
    "oov": ["flarn {x} with {y}", "phosphor {x} and {y}", "add {x} and {y} pineapple",
            "divide gizmo {x} by {y}", "the squibbly of {x} and {y}"],
}
VALIDATION_NEG = ["add {x} minus {y}", "dont divide {x} by {y}", "divide by {x} then",
                  "choose {x} or {y}", "find the product and sum of {x} and {y}",
                  "calculate {x} by {y}", "add {x} and {y} then add {z} or subtract 3",
                  "please add {x} and {y} except {z}", "program that adds two numbers"]

def normalized(text):
    return " ".join("@" if re.fullmatch(r"-?[0-9]+", w) else w
                    for w in TOKENS.findall(text.lower()))

def outcome(steps, values):
    state = values[0]
    for op, right in steps:
        if op in (20,21):
            if right == 0:
                return 4, None
            if (state,right) == (-32768,-1):
                return 3, None
            q = (abs(state) // abs(right)) * (-1 if (state < 0) != (right < 0) else 1)
            state = q if op == 20 else state - q * right
        else:
            state = {17: state + right, 18: state - right, 19: state * right}[op]
        if not -32768 <= state <= 32767:
            return 3, None
    return 7, state

def encode(instructions):
    return b"".join(bytes([op]) + int(arg).to_bytes(2,"little",signed=True)
                    for op,arg in instructions).hex()

def case(split, group, family, text, labels=(), values=(), args=(), reusable=False):
    assert len(text) <= 95, text
    row = dict(split=split, group=group, family=family, text=text, labels=list(labels),
               bindings=list(values) if reusable else [], bytecode=None, status=1, output=None)
    if not labels:
        return row
    start = labels[0]
    reverse = start.startswith("R")
    left, right = values[::(-1 if reverse else 1)]
    steps = [(OPS[start],right)]
    emitted = [(1,0),(1,1),(32,int(reverse)),(OPS[start]+16,int(not reverse))] if reusable \
              else [(16,left),(OPS[start],right)]
    for label, arg in zip(labels[1:],args):
        op, value = UNARY[label] if label in UNARY else (OPS[label],arg)
        steps.append((op,value))
        emitted.append((op,value))
    row["bytecode"] = encode(emitted + [(48,0),(0,0)])
    row["status"],row["output"] = outcome(steps,(left,right))
    return row

def manifest():
    rng = random.Random(SEED)
    rows = []
    def numbers():
        x, y, z = rng.sample(range(-90,91),3)
        return dict(x=x,y=y,z=z)
    for label, templates in LEGACY.items():
        for form in templates:
            for i in range(12):
                n = numbers()
                group = "legacy" if i < 4 else "new_values"
                if i < 4:
                    n = dict(x=12+i,y=5-i,z=2)
                rows.append(case("test",group,form,form.format(**n),(label,),(n["x"],n["y"])))
    for split, data in [("validation",VALIDATION),("test",FINAL)]:
        for label, templates in data.items():
            for raw in templates:
                form = raw.rstrip("~")
                semantic = "RSUB" if raw.endswith("~") else label
                for i in range(15):
                    n = numbers()
                    group = "direction" if semantic in ("SUB","RSUB","DIV","RDIV","MOD","RMOD") else "wording"
                    lead = PREFIX[i % len(PREFIX)]+" " if i % 4 == 0 else ""
                    if lead:
                        group = "context"
                    if raw.endswith("~"):
                        n["x"],n["y"] = n["y"],n["x"]
                    vals = (n["y"],n["x"]) if raw.endswith("~") else (n["x"],n["y"])
                    rows.append(case(split,group,form,lead+form.format(**n),(semantic,),vals))
        negatives = {"invalid":VALIDATION_NEG} if split == "validation" else INVALID
        for group, forms in negatives.items():
            for form in forms:
                for _ in range(8):
                    rows.append(case(split,group,form,form.format(**numbers())))
    for i, pair in enumerate(itertools.product(REST,repeat=2)):
        n = numbers()
        start_label, form = list((label, f) for label, fs in FINAL.items() for f in fs)[i % 16]
        suffix = " then ".join(REST[label].format(x=arg) for label,arg in zip(pair,(n["z"],3)))
        line = form.format(**n)+" then "+suffix
        if len(line) > 95:
            start_label, form = "RSUB","take {x} away from {y}"
            line = form.format(**n)+" then "+suffix
        rows.append(case("test","combinations",form,line,(start_label,*pair),
                         (n["x"],n["y"]),(n["z"],3)))
    for split, forms in [
        ("validation",[("ADD","computes the sum of two numbers"),("MUL","calculates the product of two numbers")]),
        ("test",[("ADD","finds the sum of two numbers"),("SUB","subtracts two numbers"),
                 ("DIV","finds the quotient of two numbers"),("MUL","multiplies two numbers")])
    ]:
        for label, form in forms:
            for i in range(10):
                n = numbers()
                following = ("DOUBLE","TRIPLE","HALF",None)[i % 4]
                tail = " and " + REST[following] if following else ""
                rows.append(case(split,"reusable",form,PROGRAM[i % 2]+" "+form+tail,
                                 (label,following) if following else (label,),
                                 (n["x"],n["y"]),(0,) if following else (),True))
    for a,b in [(32767,1),(-32768,-1),(12,0),(-7,3),(7,-3),(0,0),(-32768,0)]:
        for label, forms in LEGACY.items():
            form = forms[0]
            rows.append(case("test","arithmetic",form,form.format(x=a,y=b),(label,),(a,b)))
    return rows

class Program(c.Structure):
    _fields_ = [("code", c.c_uint8*96), ("length", c.c_uint8)]

class VM(c.Structure):
    _fields_ = [("acc",c.c_int16),("slots",c.c_int16*2),("pc",c.c_uint8),
                ("slot",c.c_uint8),("output",c.c_int16)]

def baseline():
    path = ROOT / "host" / "benchmark-v1.dll"
    sources = ["core/compiler.c","core/bytecode.c","generated/model.c","reference/runtime.c"]
    subprocess.run(["gcc","-Wall","-Wextra","-Werror","-O2","-shared","-Icore","-Igenerated",
                    *sources,"-o",str(path)],cwd=ROOT,check=True)
    lib = c.CDLL(str(path))
    lib.compile.restype = lib.vm_run.restype = c.c_uint8
    lib.verify.restype = c.c_bool
    lib.infer.argtypes = [c.POINTER(c.c_uint8),c.POINTER(c.c_int32)]
    return lib

def run(lib, text, bindings):
    p, reusable, calls = Program(), c.c_bool(), c.c_uint32()
    status = lib.compile(text.encode(),c.byref(p),c.byref(reusable),c.byref(calls))
    if status:
        return None, status, None
    result, value = execute_program(lib,p,bindings)
    return bytes(p.code[:p.length]).hex(), result, value

def execute_program(lib,p,bindings):
    vm = VM()
    status = lib.vm_run(c.byref(vm),c.byref(p))
    while status == 6 and vm.slot < len(bindings):
        vm.slots[vm.slot] = bindings[vm.slot]
        status = lib.vm_run(c.byref(vm),c.byref(p))
    return status, vm.output if status == 7 else None

def report(records, execute):
    groups = {}
    examples = []
    for row in records:
        group = groups.setdefault(row["group"],dict(total=0, valid=0, rejected=0, exact=0,
                                                    execution=0, silent_wrong=0, wrong_result=0,
                                                    unsafe_accept=0))
        raw,status,value = execute(row)
        valid = row["bytecode"] is not None
        exact = valid and raw == row["bytecode"]
        correct = valid and (status,value) == (row["status"],row["output"]) and raw is not None
        rejected = raw is None
        silent = status == 7 and (not correct or not exact)
        for key, flag in dict(total=True,valid=valid,rejected=rejected,exact=exact,
                              execution=correct,silent_wrong=silent,
                              wrong_result=status == 7 and not correct,
                              unsafe_accept=not valid and not rejected).items():
            group[key] += flag
        if len(examples) < 30 and valid and not (correct and exact):
            examples.append(dict(text=row["text"],expected=row["output"],status=status,output=value))
    return dict(groups=groups, examples=examples)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","baseline"))
    action = parser.parse_args().action
    path = HERE / "manifest.jsonl"
    if action == "freeze":
        with path.open("xb") as f:
            f.write("".join(json.dumps(r,sort_keys=True)+"\n" for r in manifest()).encode())
        (HERE/"manifest.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"\n")
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        lib = baseline()
        versions = {split:report([r for r in rows if r["split"]==split],
                                 lambda r:run(lib,r["text"],r["bindings"]))
                    for split in ("validation","test")}
        (HERE/"baseline.json").write_text(json.dumps(versions,indent=2)+"\n")
        print(json.dumps({s:r["groups"] for s,r in versions.items()},indent=2))
