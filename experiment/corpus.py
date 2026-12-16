"""Procedural training-only families. Numbers never reach the classifier."""
from itertools import cycle
import random
from typing import NamedTuple
from benchmark import CLASSES, LEGACY, REST, normalized

# Legacy wording is deliberately included in training; its separate regression
# and numeric split do not measure generalization to new syntax.
FAMILIES = {
    "ADD": ["add {x} to {y}", "sum {x} and {y}", "the sum of {x} and {y}",
            "calculate {x} plus {y}", "find {x} plus {y}", "what is {x} plus {y}",
            "boost {x} by {y}", "combine {x} and {y}", "increase {x} by adding {y}",
            "find the total when adding {x} and {y}", "do you get {x} plus {y}"],
    "SUB": ["the difference of {x} and {y}", "calculate {x} minus {y}",
            "{x} less {y}", "reduce {x} by {y}", "decrease {x} by subtracting {y}",
            "find what is left of {x} minus {y}", "deduct {y} from {x}~"],
    "RSUB": ["take {x} from {y}", "subtract {x} away from {y}", "{x} subtracted from {y}",
             "find what remains after taking {x} from {y}", "remove {x} out of {y}",
             "what is {x} below {y}", "deduct {x} away from {y}"],
    "MUL": ["the product of {x} and {y}", "calculate {x} times {y}", "what is {x} times {y}",
            "get the product of multiplying {x} by {y}", "multiply {x} with {y}",
            "find the result of {x} times {y}", "multiply {x} and {y} together"],
    "DIV": ["the quotient of {x} and {y}", "{x} divided by {y}", "calculate {x} over {y}",
            "find the quotient of dividing {x} by {y}", "split {x} into {y} equal parts",
            "get the result when {x} is divided by {y}"],
    "RDIV": ["divide {y} by {x}~", "{x} into {y}", "how often does {x} go into {y}",
             "how many whole times can {x} fit into {y}", "what is {x} into {y}"],
    "MOD": ["{x} modulo {y}", "the remainder of {x} over {y}",
            "find the remainder of {x} modulo {y}", "get the remainder after dividing {x} by {y}",
            "what remains of {x} after division by {y}"],
    "RMOD": ["{x} into {y} with remainder", "how much is left when {y} is divided by {x}~",
             "get the remainder with {x} as divisor of {y}", "{x} goes into {y} what is left"],
}
PROGRAM_FORMS = {
    "ADD":["add two numbers","adds two numbers","sums two numbers","totals two numbers",
           "returns the sum of two numbers","gets the sum of two numbers"],
    "SUB":["subtract two numbers","subtracts two numbers","gets the difference of two numbers"],
    "MUL":["multiply two numbers","multiplies two numbers","returns the product of two numbers"],
    "DIV":["divide two numbers","divides two numbers","gets the quotient of two numbers"],
    "MOD":["returns the remainder of two numbers","gets the remainder of two numbers"],
}
FOLLOW = {
    "ADD":["increase the result by {x}","add {x} to the answer","plus {x}"],
    "SUB":["decrease the result by {x}","take {x} from the answer","minus {x}"],
    "MUL":["multiply the answer by {x}","times {x}"],
    "DIV":["divide the result by {x}","over {x}"],
    "MOD":["modulo {x}","take the remainder by {x}"],
    "DOUBLE":["double the answer","doubles the result","double"],
    "TRIPLE":["triple the answer","triples the result","triple"],
    "HALF":["halve the result","halves the result","half the answer","halve"],
}
NEGATIVE = [
    "not add {x} and {y}", "do not subtract {x} from {y}", "never multiply {x} by {y}",
    "do not use {x} or {y}", "add {x} or {y}", "multiply by {x} or {y}",
    "add {x} by {y}", "divide {x} from {y}", "product {x} minus {y}",
    "subtract from {y}", "multiply {x} divide {y}", "add add {x} and {y}",
    "get the product {x} {y}", "what is {x} plus", "add {x} and {y} and then",
    "{x} into", "subtract two", "find the quotient of two", "unknown {x} and {y}",
    "do not double the result", "double or halve the answer", "{x} multiply by",
    "difference of {x} or {y}", "the remainder after subtracting {x} by {y}",
    "the product of {x} or {y}", "total {x} minus {y}",
]

class Sample(NamedTuple):
    text: str
    label: str
    surface: str
    family: str
    x: int
    y: int

def shapes():
    for label in CLASSES[:-1]:
        forms = FAMILIES.get(label,[]) + LEGACY.get(label,[]) + PROGRAM_FORMS.get(label,[])
        forms += FOLLOW.get(label,[]) + ([REST[label]] if label in REST else [])
        for form in forms:
            if not form.endswith("~"):
                yield form,label
    for form in NEGATIVE:
        yield form,"REJECT"

def build(excluded):
    rng = random.Random(336)
    by_class = {label:[] for label in CLASSES}
    kept = []
    skipped = []
    for form, label in shapes():
        shape = normalized(form.format(x=4,y=3))
        if shape in excluded:
            skipped.append(form)
            continue
        if shape not in by_class[label]:
            by_class[label].append(shape)
            kept.append((form,label))
    # Store supervised clauses with numerical bindings. Sample uniformly across
    # each class's distinct shapes; numbers are deliberately hidden from the GRU.
    rows = []
    for label in CLASSES:
        forms = [f for f,l in kept if l == label]
        rng.shuffle(forms)
        for i, form in zip(range(3600 if label == "REJECT" else 2000),cycle(forms)):
            x,y = rng.sample(range(-32768,32768),2)
            surface = form.format(x=x,y=y)
            rows.append(Sample(normalized(surface),label,surface,form,x,y))
    rng.shuffle(rows)
    return rows,kept,skipped
