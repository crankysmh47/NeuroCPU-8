"""Quality-filtered training corpus. The frozen benchmark is used only to exclude overlap."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from itertools import product
import json
import random
import re
from manifest import HERE, PROGRAM_HEADS, load
from benchmark import CLASSES
from corpus import shapes

MORPH={
 "adds":"add","added":"add","adding":"add","subtracts":"subtract","subtracted":"subtract",
 "subtracting":"subtract","multiplies":"multiply","multiplied":"multiply","multiplying":"multiply",
 "divides":"divide","divided":"divide","dividing":"divide","increases":"increase","increased":"increase",
 "increasing":"increase","decreases":"decrease","decreased":"decrease","decreasing":"decrease",
 "returns":"return","finds":"find","calculates":"calculate","gives":"give","computes":"compute",
 "doubles":"double","triples":"triple","halves":"halve","goes":"go","times":"times"
}
LEADS=("please","could you","for my homework","i need you to","help me calculate",
       "tell me","work out","calculate","i would like to know","can you","could you tell me",
       "for this exercise","for this calculation","id like you to","would you","please tell me",
       "show me how to","i need to know","help me work out","tell me the value when you")
CUES={
 "ADD":("add {a} to {b}","sum {a} and {b}","combine {a} with {b}","increase {a} by {b}",
        "raise {a} by {b}","{a} plus {b}","increment {a} by {b}","augment {a} with {b}"),
 "SUB":("{a} minus {b}","subtract {b} from {a}","decrease {a} by {b}","reduce {a} by {b}",
        "deduct {b} from {a}","lower {a} by {b}","diminish {a} by {b}"),
 "RSUB":("take {a} away from {b}","{a} less than {b}","remove {a} from {b}",
         "take {a} off {b}","{a} below {b}","subtract {a} from {b}","deduct {a} from {b}"),
 "MUL":("multiply {a} by {b}","{a} times {b}","the product of {a} and {b}",
        "{a} multiplied by {b}","take {a} batches of {b}","scale {a} by a factor of {b}"),
 "DIV":("divide {a} by {b}","{a} over {b}","{a} divided by {b}",
        "split {a} into {b} equal groups","divide {a} into {b} equal shares","the quotient of {a} over {b}"),
 "RDIV":("divide {a} into {b}","how many times does {a} go into {b}",
         "divide {b} by {a}","how many groups of {a} are in {b}","how many {a} fit in {b}"),
 "MOD":("{a} modulo {b}","{a} mod {b}","remainder of {a} divided by {b}",
        "leftover after dividing {a} by {b}","the remainder when {a} is divided by {b}"),
 "RMOD":("remainder after dividing {b} by {a}","remainder when {a} divides {b}",
         "what is left when {a} goes into {b}","{a} into {b} with remainder"),
}
# Arity is carried by operand markers. Class meaning stays in the surface words.
FOLLOW={
 "ADD":("increase the answer by","add","add to the previous total","augment the result by","plus"),
 "SUB":("decrease the answer by","subtract","deduct","reduce the previous answer by","minus"),
 "MUL":("multiply by","scale the answer by","multiply the total by","times"),
 "DIV":("divide by","divide the total by","divide the result by","over"),
 "MOD":("mod","take the answer modulo","compute the total modulo"),
}
UNARY={
 "DOUBLE":("double {target}","take twice {target}","multiply {target} by two",
           "make {target} twice as big","two times {target}"),
 "TRIPLE":("triple {target}","take three times {target}","multiply {target} by three",
           "make {target} three times as big","threefold {target}"),
 "HALF":("halve {target}","take half of {target}","divide {target} by two",
         "cut {target} in half","half of {target}"),
}
TARGETS=("the result","the answer","the output","the total","what you got","the previous result",
         "that answer","that value","the resulting number","the number you got")
PROGRAM={
 "ADD":("add {a} to {b}","sum {a} and {b}","give the sum of {a} and {b}",
        "return the sum of two numbers","adds the two numbers","add both inputs"),
 "SUB":("subtract {b} from {a}","deduct {b} from {a}","return {a} minus {b}",
        "subtract two numbers"),
 "RSUB":("subtract {a} from {b}","deduct {a} from {b}","return {b} minus {a}"),
 "MUL":("multiply {a} by {b}","multiply both values","give the product of {a} and {b}",
        "multiply two numbers","find the product of two numbers"),
 "DIV":("divide {a} by {b}","return {a} divided by {b}","compute the quotient of two numbers"),
 "RDIV":("divide {b} by {a}","return {b} divided by {a}"),
 "MOD":("compute {a} modulo {b}","return the remainder of dividing {a} by {b}"),
 "RMOD":("compute {b} modulo {a}","return the remainder when {b} is divided by {a}"),
}
PROGRAM_VALUES=(("the first input","the second input"),("the first value","the second value"),
                ("first input","second input"),("input one","input two"),
                ("the first number","the second number"),("the first operand","the second operand"))
REVERSE=dict(SUB="RSUB",RSUB="SUB",DIV="RDIV",RDIV="DIV",MOD="RMOD",RMOD="MOD")

def normalize(text):
    words=re.findall(r"@[ab]|-?[0-9]+|[a-z]+",text.lower())
    n=0
    result=[]
    for w in words:
        if re.fullmatch(r"-?[0-9]+",w):
            result.append("@a" if n==0 else "@b")
            n+=1
        else:
            result.append(MORPH.get(w,w))
    return " ".join(result)

def skeleton(text):
    words=normalize(text).split()
    # Preserve direction-bearing prepositions and distinguish polarity.
    fillers={"a","the","of","please","my","homework","kindly","could","would","you",
             "tell","me","calculate","compute","find","give","what","is","i","need",
             "want","help","can","show","result","answer","value","that","this","then","to"}
    return tuple(w for w in words if w not in fillers)

def components(text):
    text=text.lower()
    for prefix in PROGRAM_HEADS:
        if text.startswith(prefix+" "):
            text=text[len(prefix)+1:]
            break
    return re.split(r"\s+(?:and then|then|after that)\s+|\s+and\s+(?=doubl|tripl|halv)",text)

def attest(text,label):
    words=text.split()
    if label=="REJECT":
        return True
    if any(w in words for w in ("never","not","or","either","unless","absolute","rounded","rounding","floor","ceiling","ratio","fraction","decimal","square","power")):
        return False
    if (text.endswith((" produces"," makes"," gives"," equals"," by"," from"," into"," of"))
        or "difference between" in text
        or "how much does" in text and ("increase" in text or "grow" in text)):
        return False
    # Check explicit arithmetic infixes independently of the language judge.
    for phrase,wanted in (("@a minus @b","SUB"),("@a less than @b","RSUB"),
                           ("@a divided by @b","DIV"),("@a plus @b","ADD"),
                           ("@a times @b","MUL"),("@a modulo @b","MOD")):
        if phrase in text and label!=wanted and not (wanted=="DIV" and label in ("MOD","RMOD")):
            return False
    return True

def build():
    rows=load()
    held={skeleton(part) for row in rows for part in components(row["text"])}
    held_by_len=defaultdict(list)
    for s in held:
        held_by_len[len(s)].append(s)
    cache={}
    accepted={}
    conflicts=set()
    counts=Counter()
    def add(text,label,origin):
        text=normalize(text)
        if not text or len(text.replace("@a","-12").replace("@b","5"))>95 or len(text.split())>20:
            counts[origin+"_length"]+=1
            return
        shape=skeleton(text)
        if shape not in cache:
            cache[shape]=shape in held or (len(shape)>=6 and any(
                SequenceMatcher(None,shape,other,autojunk=False).ratio()>=.88
                for l in range(len(shape)-1,len(shape)+2) for other in held_by_len[l]))
        if cache[shape]:
            counts[origin+"_held_similarity"]+=1
            return
        if not attest(text,label):
            counts[origin+"_semantic_rule"]+=1
            return
        previous=accepted.get(text)
        if previous and previous[0]!=label:
            conflicts.add(text)
        if previous:
            counts[origin+"_duplicate"]+=1
            return
        accepted[text]=(label,origin)
    for row in (json.loads(x) for x in (HERE/"generation.jsonl").read_text().splitlines()):
        for surface in row["verified"]:
            text=re.sub(r"\bp\b","@a",surface)
            text=re.sub(r"\bq\b","@b",text)
            add(text,row["label"],"qwen")
    for label,forms in CUES.items():
        for form in forms:
            swapped=form.index("{b}")<form.index("{a}")
            if swapped:
                use=REVERSE.get(label,label)
                text=form.format(a="@b",b="@a")
            else:
                use=label
                text=form.format(a="@a",b="@b")
            add(text,use,"trusted")
            for prefix in LEADS:
                if not text.startswith(("how ","what ")):
                    add(prefix+" "+text,use,"context")
            for bad in ("do not "+text,text+" or subtract the result",
                        text+" and @b",text+" but only if it is positive"):
                add(bad,"REJECT","contrast")
    for label,verbs in FOLLOW.items():
        for verb in verbs:
            for prefix in ("","now ","next ","afterwards ","please ","using the previous answer ","and "):
                add(prefix+verb+" @a",label,"continuation")
    for label,forms in UNARY.items():
        for form,target in product(forms,TARGETS):
            add(form.format(target=target),label,"continuation")
    for label,forms in PROGRAM.items():
        for form,(a,b) in product(forms,PROGRAM_VALUES):
            add(form.format(a=a,b=b),label,"reusable")
            if "{" in form:
                add(form.format(a=a,b=b)+" or multiply the numbers","REJECT","contrast")
    for form,label in shapes():
        add(form.format(x=12,y=5),label,"v2_bank")
    # Compose natural wrappers only with short, independently verified clauses.
    for text,(label,origin) in list(accepted.items()):
        if origin!="qwen" or label=="REJECT" or len(text.split())>10:
            continue
        if text.startswith(("what ","how ","which ","if ","when ")):
            continue
        for lead in LEADS[:5]:
            if not text.startswith(lead+" "):
                add(lead+" "+text,label,"context_qwen")
        add("never "+text,"REJECT","contrast")
        if "@a" in text and "@b" in text:
            add(text.replace("@b","",1),"REJECT","contrast")
    corpus=[(text,label,origin) for text,(label,origin) in sorted(accepted.items()) if text not in conflicts]
    counts["label_conflicts"]=len(conflicts)
    counts.update(origin for _,_,origin in corpus)
    counts["distinct"]=len(corpus)
    counts["skeletons"]=len({skeleton(x) for x,_,_ in corpus})
    counts["vocabulary"]=len({w for x,_,_ in corpus for w in x.split()})
    (HERE/"data-counts.json").write_text(json.dumps(dict(counts),indent=2)+"\n")
    (HERE/"training-forms.jsonl").write_text("".join(json.dumps(r)+"\n" for r in corpus))
    print(dict(counts))
    return corpus

if __name__=="__main__":
    build()
