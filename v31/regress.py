"""Regression of each allowed frame and all fitting two-tail combinations."""
import ctypes as c
from itertools import product
import json
from release_train import INITIAL, PROGRAM, TAIL, HERE, ROOT
from bench import LANG, oracle
from verify import compile_one

def render(s,a,b=0):
    return s.replace("@a",str(a)).replace("@b",str(b))

def main():
    cpu=c.CDLL(str(ROOT/"host/neuro.dll"))
    cpu.compile.restype=cpu.vm_run.restype=c.c_uint8
    count=invalid=0
    def test(text,op,a,b,tail=(),program=False):
        nonlocal count
        assert len(text)<=95
        got,calls=compile_one(cpu,text,[a,b] if program else [])
        expected=list(oracle(op,a,b,tail,program))
        assert got==expected and calls==1+len(tail),(text,got,expected,calls)
        count+=1
    def reject(text):
        nonlocal invalid
        got,_=compile_one(cpu,text,[])
        assert got[0] is None,(text,got)
        invalid+=1

    for program,bank in [(False,INITIAL),(True,PROGRAM)]:
        for s,op in bank:
            def first(a,b):
                return ("make a program that " if program else "")+render(s,a,b)
            base=first(19,6)
            for a,b in [(19,6),(-11,3),(0,-4),(-32768,-1),(32767,2),(7,0)]:
                test(first(a,b),op,a,b,program=program)
            for prefix in LANG["contexts"]+["please","please for my homework","calculate"]:
                if len(prefix)+1+len(base)<=95:
                    test(prefix+" "+base,op,19,6,program=program)
            if program:
                for p in LANG["requests"]:
                    test(p+" "+s,op,19,6,program=True)
            for t,k in TAIL:
                for sep in (" then "," and then "," and "):
                    line=base+sep+render(t,3)
                    if len(line)<=95:test(line,op,19,6,[(k,3)],program)
            for (t,k),(u,j) in product(TAIL,repeat=2):
                line=base+" then "+render(t,3)+" then "+render(u,4)
                if len(line)<=95:test(line,op,19,6,[(k,3),(j,4)],program)
            for line in ["not "+base,"never "+base,base+" or add 2",base+" then",
                         base+" then then halve it",base+" 33",base+" unless it is zero",
                         base+" then add 2 then triple it then add 3"]:
                reject(line)
    for text,want in [
            ("set a to 4 then increase a by 3 then triple the result",21),
            ("set b to 12 then divide 3 into b then add b",16),
            ("set a to 7 then set b to 3 then subtract b from a then halve it",2),
            ("set a to 3 then scale a by a factor of 4",12),
            ("please increase 12 by 5",17),("what is 5 less than 12",7),
            ("add 12 and 5 then triple the result",51),
            ("subtract 7 from 9 then halve the result",1)]:
        got,_=compile_one(cpu,text,[])
        assert got[2]==want,(text,got)
    for text in ["set a to 2 then triple b","set b to 2 then increase a by 3",
                 "find the maximum after adding 1 and 2","add 2 and 3 then triple it unless zero",
                 "make a program that adds two numbers then add a","triple 5 and then",
                 "increase 12 by 5 then triple this","halve 10 and then and triple it"]:
        reject(text)
    result=dict(exact=count,invalid_rejected=invalid,extra_values=8,initial=len(INITIAL),
                programs=len(PROGRAM),continuations=len(TAIL))
    print(result)
    (HERE/"release_model"/"regression.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
