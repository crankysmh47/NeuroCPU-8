import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"experiment"))
from benchmark import case
PROGRAM_HEADS=("create a program that","create a program to","write a program that","write a program to",
               "make a program to","design a program that","build a program to","make a program that","i need a program that")
banks={
"validation":[("ADD","get the sum of {x} with {y}"),("RSUB","take {x} off the number {y}"),("MUL","give {x} times the quantity {y}"),("DIV","calculate {x} divided by the number {y}")],
"calibration":[("ADD","give the sum when you add {x} to {y}"),("SUB","give {x} after you subtract {y} from it"),("MUL","compute the product for {x} and {y}"),("RDIV","use {x} to divide the number {y}")],
"bounded":[("ADD","please give {x} with {y} added"),("SUB","reduce the number {x} by {y}"),("RSUB","what is left after taking {x} from {y}"),("MUL","return {x} times the number {y}"),("DIV","find how much {x} over {y} is"),("MOD","give {x} modulo the number {y}")],
"challenge":[("ADD","increment the balance {x} by {y}"),("SUB","what remains of {x} following expenditure of {y}"),("RDIV","with divisor {x} report the quotient for dividend {y}"),("RMOD","report the residue for modulus {x} applied to {y}"),("MUL","find the total in {x} bundles containing {y} apiece")]}
negatives={"validation":["do not multiply {x} by {y}"],"calibration":["subtract {x} from {y} or add them"],"bounded":["never add {x} to {y}","compute the difference between {x} and {y}","find the maximum after adding {x} and {y}"],"challenge":["derive the median of {x} and {y}","add {x} and {y} only if they are positive"]}
def load():
    raw=(HERE/"manifest.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(HERE/"manifest.sha256").read_text().strip()
    return [json.loads(line) for line in raw.splitlines()]
if __name__=="__main__":
    rows=[]
    for split,forms in banks.items():
        for label,form in forms:
            for x,y in ((12,5),(-31,7),(24,0),(32767,3)):
                rows.append(case(split,"valid",form,form.format(x=x,y=y),(label,),(x,y)))
        for form in negatives[split]:
            for x,y in ((17,4),(-9,5)):
                rows.append(case(split,"invalid",form,form.format(x=x,y=y)))
    raw="".join(json.dumps(row,sort_keys=True)+"\n" for row in rows).encode("ascii")
    with (HERE/"manifest.jsonl").open("xb") as f: f.write(raw)
    (HERE/"manifest.sha256").write_text(hashlib.sha256(raw).hexdigest()+"\n")
