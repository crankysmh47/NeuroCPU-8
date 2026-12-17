"""Check all guarded literal forms and generate expanded AVR bytecode fixtures."""
import ctypes as c
import json
from bench import HERE,ROOT,LANG,oracle,render
from verify import compile_one

def main():
    cpu=c.CDLL(str(ROOT/"host/neuro.dll"))
    cpu.compile.restype=cpu.vm_run.restype=c.c_uint8
    audited=0
    for op,forms in LANG["development"].items():
        for form in forms:
            for a,b in ((19,6),(-8,3),(9,0)):
                text=render(form,a,b)
                patterns=[((lead+" "+text).strip(),()) for lead in [""]+LANG["contexts"]]
                patterns.extend((text+" then "+render(f,3,0),((o,3),))
                     for o,templates in LANG["continuations"].items() for f in templates)
                for line,tail in patterns:
                    got,calls=compile_one(cpu,line,[])
                    expected=list(oracle(op,a,b,tail))
                    assert calls and got==expected,(line,got,expected)
                    audited+=1
    dev=json.loads((HERE/"evaluation.json").read_text())["development"]
    entries=[]
    for row in dev:
        if row["text"].startswith("make a program"):continue
        bytecode,status,value=row["expected"]
        packed="".join("\\x"+f"{o:02x}" for o in bytes.fromhex(bytecode))
        entries.append(f'  {{"{row["text"]}","{packed}",{len(bytecode)//2},{status},{value or 0}}},')
    header="static const struct {char line[96];char code[24];uint8_t n,s;int16_t value;} expanded_cases[] FLASH = {\n"
    (ROOT/"host/target_v31.h").write_text(header+"\n".join(entries)+"\n};\n")
    result=dict(checked_literal_trials=audited,additional_avr_fixtures=len(entries))
    (HERE/"inventory.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":main()
