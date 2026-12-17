"""Frozen family holdout. The oracle uses independent structured arithmetic."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"v21"),str(HERE.parent/"experiment")]
from benchmark import case

FINAL={
"ADD":["find {x} with {y} added to it","add up the amounts {x} and {y}","what do {x} and {y} make when combined",
       "add {x} then include {y} in the same total","augment the quantity {x} with another {y}",
       "sum together the amounts {x} and {y}","bring {x} up by {y}"],
"SUB":["take {x} and subtract {y} from that number","give me the result of subtracting {y} from {x}~",
       "what is {x} with {y} removed from it","diminish the amount {x} by {y}",
       "reduce the starting balance {x} by {y}","deduct an amount of {y} from {x}~"],
"RSUB":["with {x} deducted what remains of {y}","what is left if {x} is taken away from {y}",
        "subtract the quantity {x} from the quantity {y}","knock {x} off a starting amount of {y}",
        "what number is {x} fewer than {y}","what is {x} below a starting value of {y}"],
"MUL":["what does multiplying {x} by a factor of {y} give","what would {x} sets of size {y} total",
       "compute {x} scaled up by a factor of {y}","use {x} and {y} as factors and get their product",
       "find the product when you multiply {x} with {y}","take {x} repeated {y} times and add those copies"],
"DIV":["divide the starting quantity {x} evenly across {y} buckets","work out the quotient for {x} over {y}",
       "how large is each whole share when you split {x} among {y} groups",
       "how much does each get if {x} is divided among {y}","take {x} as the dividend and divide by {y}",
       "use {x} as the numerator and {y} as the denominator and give the whole quotient"],
"RDIV":["tell me how often a group of {x} fits inside {y}","divide into groups of size {x} starting with {y}",
        "take the quotient using {x} to divide {y}","the divisor should be {x} and the amount divided should be {y}",
        "how many complete lots of size {x} can be made from {y}","with {x} underneath {y} give me the integer quotient"],
"MOD":["tell me the leftover when {x} is broken into groups of size {y}","what is the remainder for {x} taken modulo {y}",
       "return the remainder after cutting {x} into chunks of {y}","give the residue of {x} modulo {y}",
       "take the modulus of {x} with base {y}","how much of {x} remains after making whole batches of {y}"],
"RMOD":["after making batches of size {x} from {y} give the surplus","what remains with modulus {x} applied to {y}",
        "use {x} as divisor and {y} as dividend and get the residue","show the leftovers with group size {x} and total {y}",
        "if you place {y} into groups of {x} show what is left~","find the residue when {x} is the modulus of {y}"],
}
VALIDATION={
"ADD":["pool {x} with the amount {y}","give {x} increased by another {y}"],
"SUB":["report how much of {x} is left after spending {y}","subtract an extra {y} from {x}~"],
"RSUB":["take away the amount {x} from a total of {y}","give the result of {y} with {x} subtracted~"],
"MUL":["use {x} as a multiplier on the number {y}","find {x} times as much as {y}"],
"DIV":["start with {x} and find its quotient on division by {y}","how much is each integer share of {x} across {y} people"],
"RDIV":["find the quotient with {x} underneath and {y} on top","count the complete groups of size {x} in {y}"],
"MOD":["find the remainder if {x} is split by {y}","give the part of {x} left over when grouping by {y}"],
"RMOD":["using a group size of {x} and total of {y} report the leftover","use modulus {x} on {y} and return the residue"],
}
CALIBRATION={
"ADD":["find the result of increasing {x} by the amount {y}","tell me the combined worth of {x} and {y}"],
"SUB":["subtract {y} from an initial value of {x}~","find {x} reduced by removing {y}"],
"RSUB":["how much is left when you deduct {x} from a starting value of {y}","remove {x} from {y} and give what stays"],
"MUL":["apply a factor of {x} to the quantity {y}","what is the product if the factors are {x} and {y}"],
"DIV":["obtain the quotient of dividend {x} against divisor {y}","split the quantity {x} into {y} equal portions"],
"RDIV":["take {x} as divisor for the number {y} and return the quotient","what number of full chunks of {x} are in {y}"],
"MOD":["what is left after you divide the amount {x} by {y}","give me the remainder from grouping {x} by {y}"],
"RMOD":["how much is left with chunks of {x} taken from {y}","using {x} as the modulus take the remainder of {y}"],
}
TAILS={
"validation":[("ADD","increase the previous answer by {z}"),("DIV","divide the previous answer by {z}"),
              ("TRIPLE","make that amount threefold"),("SUB","reduce the subtotal by {z}")],
"calibration":[("HALF","cut the computed value into two equal parts"),("MUL","multiply that new quantity by {z}"),
               ("MOD","find that value modulo {z}"),("ADD","put another {z} onto the total")],
"final":[("ADD","put {z} more onto what you got"),("SUB","lower the result you got by {z}"),
         ("MUL","multiply the result you just calculated by {z}"),("DIV","divide the whole result evenly into {z} parts"),
         ("MOD","give the remainder of that result modulo {z}"),("DOUBLE","make that number twice as big"),
         ("TRIPLE","give three times the new subtotal"),("HALF","halve what you just computed")],
}
PROGRAMS={
"validation":[("ADD","write a program that adds the supplied values together"),("RDIV","build a program to divide the second number by the first")],
"calibration":[("MOD","create a program to compute the first input modulo the second"),("RSUB","write a program that removes the first value from the second")],
"final":[("ADD","create a program to combine both supplied quantities"),("SUB","write a program to deduct the second operand from the first"),
         ("RSUB","build a program to reduce the second operand by the first"),("MUL","design a program that returns the product of its inputs"),
         ("DIV","create a program that gives the quotient of the first number over the second"),
         ("RDIV","make a program to return the second value divided by the first"),
         ("MOD","write a program that returns the residue of the first input modulo the second"),
         ("RMOD","write a program to apply the first input as a modulus to the second")],
}
NEGATIONS={
"validation":["never {c}","{c} or leave the answer blank","tell me both the value and its logarithm after you {c}"],
"calibration":["whatever you do dont {c}","{c} unless the last result was positive","guess a number and {c}"],
"final":["please do not {c}","{c} but do not actually carry out the operation","{c} or compute its reciprocal",
         "square each operand before you {c}","{c} only when the answer is negative",
         "show the maximum of the two operands after you {c}","{c} and repeat until there is no remainder",
         "pretend you know the missing number and {c}"]}
HARD=[
 "please raise {x} to the power {y}","get the difference between {x} and {y} without an order",
 "multiply {x} divided by {y} but do not finish","add {x} to {y} except when {z} is zero",
 "calculate the {x} remainder by","add {x} and {y} and subtract them both",
 "work out the greatest common divisor of {x} and {y}","convert {x} into a percent of {y}",
 "rotate the bits of {x} by {y}","average the first input with {x} and {y}",
 "what is the quotient of {x} and the other number","please add {x} and then subtract",
]
CONTEXT={
"validation":["could you tell my teacher how to","as a quick check"],
"calibration":["for the next question i want you to","for a classroom exercise"],
"final":["for my worksheet today","could you help with this example","for a practice problem",
         "before i check my own work","just for this homework exercise"],
}
def materialize(form,v):
    swap=form.endswith("~")
    text=form.rstrip("~").format(**v)
    return text,(v["y"],v["x"]) if swap else (v["x"],v["y"])

def partition(split,forms):
    rng=random.Random(dict(validation=172,calibration=471,final=925)[split])
    used=set()
    final=split=="final"
    def emit(group,family,text,labels=(),values=(),args=(),reuse=False,critical=False,trial=0):
        if len(text)>95: return
        key=(text,tuple(values) if reuse else ())
        if key in used: return
        used.add(key)
        row=case(split,group,family,text,labels,values,args,reuse)
        row.update(critical=critical,trial=trial)
        return row
    pairs=[(label,f) for label,bank in forms.items() for f in bank]
    for i,(label,form) in enumerate(pairs):
        n=dict(zip("xyz",rng.sample(range(2,49),3)))
        text,values=materialize(form,n)
        if form.endswith("~"):
            label={"SUB":"RSUB","RSUB":"SUB","DIV":"RDIV","RDIV":"DIV","MOD":"RMOD","RMOD":"MOD"}.get(label,label)
        group=("direction" if label in ("RSUB","RDIV","RMOD") else
               ["known_construction","morphology","unfamiliar_synonym","natural"][i%4])
        yield emit(group,form,text,(label,),values,critical=group=="direction")
        for j,lead in enumerate(CONTEXT[split]):
            yield emit("context",form+" / "+lead,lead+" "+text,(label,),values)
        for follow,tail in TAILS[split]:
            yield emit("composition",form+" / "+tail,text+" then "+tail.format(**n),(label,follow),values,(n["z"],))
        for neg in NEGATIONS[split]:
            yield emit("invalid",form+" / "+neg,neg.format(c=text),critical=True)
        if final and i%5==0:
            for j,(a,b) in enumerate(((-32768,-1),(32767,0),(1,0),(-7,3)),1):
                t,v=materialize(form,dict(x=a,y=b,z=1))
                yield emit("boundary",form,t,(label,),v,critical=True,trial=j)
    for i,(label,form) in enumerate(PROGRAMS[split]):
        values=tuple(rng.sample(range(2,30),2))
        yield emit("reusable",form,form,(label,),values,reuse=True,critical=True)
        for follow,tail in TAILS[split]:
            z=rng.randrange(2,15)
            t=tail.format(z=z)
            yield emit("reusable",form+" / "+tail,form+" then "+t,(label,follow),values,(z,),True,True)
    if final:
        for form in HARD:
            yield emit("invalid",form,form.format(x=12,y=5,z=2),critical=True)
    # Scope declared before training: no context, no compositional tails,
    # explicit operand links, four operations and reverse forms.
    bounded={
      "validation":[("ADD","add together {x} and {y}"),("SUB","find {x} less {y}"),("MUL","work out {x} times {y}")],
      "calibration":[("ADD","tell me {x} plus {y}"),("RSUB","take {x} from the number {y}"),
                     ("DIV","give the quotient of {x} divided by {y}")],
      "final":[("ADD","compute {x} plus the amount {y}"),("ADD","find the sum with {x} added to {y}"),
               ("SUB","take {x} minus the number {y}"),("RSUB","take {x} away from the number {y}"),
               ("RSUB","find what remains after taking {x} from {y}"),
               ("MUL","calculate {x} multiplied by the number {y}"),("MUL","find the product using {x} and {y}"),
               ("DIV","give the result of dividing {x} by the number {y}"),("RDIV","calculate how many times {x} fits into {y}"),
               ("MOD","give the remainder of {x} modulo the number {y}"),("RMOD","find the remainder using {x} as divisor for {y}")]}
    for label,form in bounded[split]:
        for j,(x,y) in enumerate(((21,8),(-15,4),(17,-3))):
            yield emit("bounded",form,form.format(x=x,y=y),(label,),(x,y),critical=True,trial=j)

def read():
    raw=(HERE/"manifest.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(HERE/"manifest.sha256").read_text().strip()
    return [json.loads(line) for line in raw.splitlines()]

if __name__=="__main__":
    rows=[r for split,forms in (("validation",VALIDATION),("calibration",CALIBRATION),("final",FINAL))
          for r in partition(split,forms) if r is not None]
    raw="".join(json.dumps(r,sort_keys=True)+"\n" for r in rows).encode("ascii")
    with (HERE/"manifest.jsonl").open("xb") as f: f.write(raw)
    (HERE/"manifest.sha256").write_text(hashlib.sha256(raw).hexdigest()+"\n")
    print(dict(Counter((r["split"],bool(r["bytecode"])) for r in rows)))
