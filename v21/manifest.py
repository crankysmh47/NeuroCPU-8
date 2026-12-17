"""Predeclared independent partitions and signed-bytecode oracle."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"experiment"))
from benchmark import case

# Each entry is label, first-occurrence-ordered template. Splits reserve
# constructions rather than replacing numbers in a training template.
FAMILIES={
 "validation": [
 ("ADD","total up {x} together with {y}"), ("SUB","shrink {x} by {y}"),
 ("RSUB","knock {x} off of {y}"), ("MUL","take {x} lots of {y}"),
 ("DIV","share {x} equally among {y}"), ("RDIV","using {x} as divisor divide {y}"),
 ("MOD","give the remainder for {x} over {y}"), ("RMOD","with divisor {x} find the remainder of {y}"),
 ],
 "calibration":[
 ("ADD","put {x} and {y} together and give their sum"), ("SUB","reduce {x} by exactly {y}"),
 ("RSUB","{x} is to be taken off {y}"), ("MUL","work out {x} groups of {y}"),
 ("DIV","for dividend {x} use divisor {y} and give the quotient"), ("RDIV","as divisor use {x} for {y}"),
 ("MOD","report what is left over after dividing {x} by {y}"),
 ("RMOD","given divisor {x} report the remainder for dividend {y}"),
 ],
 "final":[
 ("ADD","sum these quantities {x} together with {y}"), ("ADD","join {x} to {y} and tell me the total"),
 ("ADD","by how much does {x} grow when you add {y} to it~"),
 ("SUB","start at {x} and deduct {y} from it"), ("SUB","lower {x} by precisely {y}"),
 ("RSUB","deduct {x} from the amount {y}"), ("RSUB","what is left of {y} once you take {x} away~"),
 ("RSUB","with {x} removed from it what does {y} become"),
 ("MUL","work out the product with factors {x} and {y}"),
 ("MUL","what is the value of {x} copies of {y}"),
 ("DIV","what share of {x} goes to each of {y} recipients"),
 ("DIV","using dividend {x} and divisor {y} find the quotient"),
 ("RDIV","if the divisor is {x} and the dividend is {y} give the quotient"),
 ("RDIV","how often can {x} fit within {y}"),
 ("MOD","after splitting {x} into groups of {y} give the leftover"),
 ("MOD","what remainder comes from dividend {x} with divisor {y}"),
 ("RMOD","with group size {x} what is left over from {y}"),
 ("RMOD","give the remainder if the divisor is {x} and the dividend is {y}"),
 ]}
PROGRAMS={
 "validation":[("ADD","create a program that combines both inputs"),
               ("MUL","create a program that calculates the product of two numbers")],
 "calibration":[("DIV","write a program to return the quotient of two inputs"),
                ("SUB","write a program to subtract the second input from the first")],
 "final":[("ADD","build a program to add the first input to the second"),
          ("MUL","write a program that works out the product of two values"),
          ("SUB","create a program that takes the second value off the first"),
          ("RSUB","create a program to subtract the first input from the second"),
          ("DIV","make a program to divide the first value by the second"),
          ("MOD","design a program that returns the remainder of the first value over the second"),
          ("RMOD","create a program to return the second input modulo the first")],
 }
TAILS={
 "validation":[("DOUBLE","double that answer"),("ADD","increment that result by {z}"),
               ("MUL","multiply the new result by {z}"),("DIV","share the answer among {z}")],
 "calibration":[("TRIPLE","make the answer three times as large"),("SUB","reduce that total by {z}"),
                ("MUL","scale that total by {z}"),("HALF","cut that total in half")],
 "final":[("DOUBLE","make the resulting value twice as large"),
          ("TRIPLE","take three copies of that answer"),("HALF","retain half of that value"),
          ("ADD","increase what you got by {z}"),("SUB","take {z} off the answer you got"),
          ("MUL","scale the resulting value by {z}"),("DIV","split the answer into {z} equal parts"),
          ("MOD","return the leftover after grouping that answer by {z}")],
 }
NEGATIVE={
 "validation":["compute {x} to the power {y}","add {x} using {y} or maybe subtract",
               "you should not take {x} from {y}","divide {x} once by"],
 "calibration":["average {x} together with {y}","add or multiply {x} by {y}",
                "do anything except subtract {x} from {y}","calculate {x} and leave {y} unchanged"],
 "final":["how large is the absolute difference between {x} and {y}",
          "do not return the sum of {x} and {y}","divide {x} by {y} or multiply them",
          "subtract from {x} and also from {y}","calculate {x} to the nearest {y}",
          "make a program that may either add or divide both inputs",
          "handle the dividend {x} and the divisor {y} however you want",
          "multiply both {x} and {y} by {z} at the same time",
          "swap {x} with {y} and do nothing else","add {x} and {y} but only if it is positive",
          "how many times can go into {x} after dividing by {y}",
          "take the average of {x} and {y} and then halve it",
          "compute {x} xor {y}","subtract {x} from {y} and do not give me the answer",
          "take {x} and {y} and use an operation","multiply {x} by {y} divided",
          "add {x} to {y} and to {z}","after subtracting {x} from {y} then",
          "do not make a program that adds the inputs","find the geometric mean of {x} and {y}",
          "spin {x} against {y} using a flarn","give the difference between {x} and {y}",
          "for {x} and {y} give me both their product and their sum"],
 }
PROGRAM_HEADS=("create a program that","create a program to","write a program that",
               "write a program to","make a program to","design a program that",
               "build a program to","make a program that","i need a program that")

def partition(split):
    seed={"validation":347,"calibration":763,"final":952}[split]
    rng=random.Random(seed)
    final=split=="final"
    forms=[(label,form) for label,form in FAMILIES[split] if not form.endswith("~")]
    def values():
        x,y,z=rng.sample(range(-91,92),3)
        return dict(x=x,y=y,z=z)
    for label,form in forms:
        for i in range(44 if final else 12):
            v=values()
            group="direction" if label in ("SUB","RSUB","DIV","RDIV","MOD","RMOD") else "binary"
            row=case(split,group,form,form.format(**v),(label,),(v["x"],v["y"]))
            row["critical"]=group=="direction" and i<6
            yield row
    for i in range(250 if final else 48):
        label,form=forms[i%len(forms)]
        follow,tail=TAILS[split][(i//len(forms)+i)%len(TAILS[split])]
        v=values()
        text=form.format(**v)+" then "+tail.format(**v)
        if len(text)>95:
            label,form=min(forms,key=lambda item:len(item[1]))
            text=form.format(**v)+" then "+tail.format(**v)
        row=case(split,"composition",form+" / "+tail,text,(label,follow),
                 (v["x"],v["y"]),(v["z"],))
        yield row
    for label,form in PROGRAMS[split]:
        for i in range(18 if final else 12):
            v=values()
            yield case(split,"reusable",form,form,(label,),(v["x"],v["y"]),reusable=True)
    for form in NEGATIVE[split]:
        # Constant malformed forms are each evaluated once.
        for i in range((25 if final else 18) if "{" in form else 1):
            row=case(split,"invalid",form,form.format(**values()))
            row["critical"]=i<6
            yield row

def load():
    p=HERE/"manifest.jsonl"
    raw=p.read_bytes()
    assert (HERE/"manifest.sha256").read_text().strip()==hashlib.sha256(raw).hexdigest()
    return [json.loads(line) for line in raw.splitlines()]

def freeze():
    rows=[row for split in FAMILIES for row in partition(split)]
    data="".join(json.dumps(row,sort_keys=True)+"\n" for row in rows).encode("ascii")
    p=HERE/"manifest.jsonl"
    with p.open("xb") as f: f.write(data)
    (HERE/"manifest.sha256").write_text(hashlib.sha256(data).hexdigest()+"\n")
    print(Counter((r["split"],r["group"]) for r in rows))

if __name__=="__main__":
    freeze()
