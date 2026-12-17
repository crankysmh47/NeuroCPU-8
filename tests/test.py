"""Host acceptance suite, using the same C compiler and UI as the firmware."""
import ctypes as c
import itertools
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
lib = root / "host" / "neuro.dll"
language = os.environ.get("NEURO_V31") == "1"
transformer = language or os.environ.get("NEURO_V3") == "1"
variant = (["-DNEURO_V3", "-DNEURO_V31", "-DV31_TRACE", "v31/infer.c", "v31/expanded.c"] if language else
           ["-DNEURO_V3", "v3/infer.c"] if transformer else [])
if language and os.environ.get("NEURO_V31_WIDE")=="1":
    raise ValueError("Use b3c04d5 for the previous wide experiment")
subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", "-shared",
                "-Icore", "-Igenerated", "generated/model.c", "core/compiler.c",
                "core/bytecode.c", "core/ui.c", "reference/runtime.c", "host/shim.c",
                *variant, "-o", str(lib)], cwd=root, check=True)
cpu = c.CDLL(str(lib))
if language:
    cpu.v31_check_trace.restype = c.c_bool
    assert cpu.v31_check_trace()
    print("Exact V3.1 intermediate tensor witness passed")
u8, u32, i16 = c.c_uint8, c.c_uint32, c.c_int16

class Program(c.Structure):
    _fields_ = [("code", u8 * 96), ("length", u8)]

class VM(c.Structure):
    _fields_ = [("acc", i16), ("slots", i16 * 2), ("pc", u8), ("slot", u8), ("output", i16)]

class UI(c.Structure):
    _fields_ = [("calls", u32), ("scratch", Program), ("saved", Program), ("vm", VM),
                ("line", c.c_char * 96), ("tapped", u32), ("length", u8),
                ("cycle", u8), ("pending", u8), ("screen", u8), ("error", u8)]

class Keys(c.Structure):
    _fields_ = [("since", u32), ("scanned", u32), ("candidate", u8),
                ("stable", u8), ("locked", c.c_bool)]

class Display(c.Structure):
    _fields_ = [("cells", c.c_char * 32), ("cursor", u8)]

cpu.compile.argtypes = [c.c_char_p, c.POINTER(Program), c.POINTER(c.c_bool), c.POINTER(u32)]
cpu.vm_run.argtypes = [c.POINTER(VM), c.POINTER(Program)]
cpu.verify.restype = c.c_bool
cpu.ui_key.argtypes = [c.POINTER(UI), u8, u32]
cpu.ui_tick.argtypes = [c.POINTER(UI), u32]
cpu.keys_sample.argtypes = [c.POINTER(Keys), u8, u32]
cpu.keys_sample.restype = u8
for name in ("compile","vm_run","arithmetic","decimal"):
    getattr(cpu,name).restype = u8

ERROR = {1:"SYNTAX ERROR",2:"UNSET VARIABLE",3:"OVERFLOW",4:"DIV BY ZERO",8:"FULL"}
def encoded(*instructions):
    return b"".join(bytes([op]) + value.to_bytes(2, "little", signed=True)
                    for op, value in instructions)

def run(program, values=(7, 5)):
    vm = VM()
    trace = []
    while True:
        status = cpu.vm_run(c.byref(vm), c.byref(program))
        trace.append((vm.pc, status, vm.acc))
        if status != 6:
            return vm.output if status == 7 else ERROR[status], trace
        vm.slots[vm.slot] = values[vm.slot]

def command(line):
    p, saved, calls = Program(), c.c_bool(), u32()
    status = cpu.compile(line.encode(), c.byref(p), c.byref(saved), c.byref(calls))
    return status,p,calls.value

def check(line, outcome, expected=None, values=(7,5)):
    status,p,calls = command(line)
    if expected is not None:
        assert status == 0 and bytes(p.code[:p.length]) == expected, line
    result = ERROR[status] if status else run(p,values)[0]
    assert result == outcome, (line,result,outcome)
    return p,calls

# Hand-coded VM fixtures exercise each instruction independent of compiler.
manual = encoded((1,0),(1,1),(32,0),(33,1),(19,2),(48,0),(0,0))
p = Program((u8 * 96).from_buffer_copy(manual.ljust(96,b"\0")),len(manual))
assert cpu.verify(c.byref(p))
assert run(p) == (24, [(3,6,0),(6,6,0),(21,7,24)])
# Step through prefix lengths to observe every instruction independently.
vm = VM()
trace = []
for pc in range(0,len(manual),3):
    step = manual[pc:pc+3]
    code = step if step == bytes(3) else step + bytes(3)
    fragment = Program((u8 * 96).from_buffer_copy(code.ljust(96,b"\0")),len(code))
    vm.pc = 0
    status = cpu.vm_run(c.byref(vm),c.byref(fragment))
    trace.append((step.hex(),vm.acc,vm.output,status))
    if status == 6:
        vm.slots[vm.slot] = (7,5)[vm.slot]
assert [row[1] for row in trace] == [0,0,7,12,24,24,24]
assert vm.output == 24 and status == 7
print("Hand-coded instruction trace (bytes, accumulator, output register, status):",trace)
for raw in [
    b"", bytes([255,0,0]), encoded((1,2),(0,0)),
    bytes([1,1,1,0,0,0]), encoded((32,0),(48,0),(0,0)),
    encoded((16,1),(48,0)), encoded((16,1),(48,0),(0,0),(0,0)),
    encoded((48,0),(0,0)), encoded((16,1),(48,1),(0,0)),
]:
    p = Program((u8 * 96).from_buffer_copy(raw.ljust(96,b"\0")),len(raw))
    assert not cpu.verify(c.byref(p)), raw

vectors = json.loads((root/("v31/vectors.json" if language else "v3/vectors.json" if transformer else "generated/vectors.json")).read_text())["vectors"]
for vector in vectors:
    scores = (c.c_int32 * 7)()
    cpu.infer((u8 * 4)(*vector["tokens"]),scores)
    assert list(scores) == vector["scores"], vector["form"]
    if transformer:
        cpu.infer_trace.restype = c.c_int32
        assert cpu.infer_trace((u8 * 4)(*vector["tokens"]), scores) == vector["trace"]
print(f"Python and host C exact scores: {len(vectors)} forms")
golden = json.loads((root/"tests/golden.json").read_text())
for line,outcome,*code in golden:
    check(line,outcome,bytes.fromhex(code[0]) if code else None)

forms = [
    ("add 8 and 3",17,11), ("8 plus 3",17,11),
    ("subtract 3 from 8",18,5), ("8 minus 3",18,5),
    ("multiply 8 by 3",19,24), ("8 times 3",19,24),
    ("divide 8 by 3",20,2), ("8 over 3",20,2), ("8 mod 3",21,2),
]
for line,op,value in forms:
    check(line,value,encoded((16,8),(op,3),(48,0),(0,0)))
for verb,op,value in [("adds",17,10),("subtracts",18,4),("multiplies",19,21),("divides",20,2)]:
    check(f"make a program that {verb} two numbers", value,
          encoded((1,0),(1,1),(32,0),(op+16,1),(48,0),(0,0)),values=(7,3))
for separator in (" then "," and then "," and "):
    check("PLEASE,  Add 8 and 3" + separator + "doubles the result!",22,
          encoded((16,8),(17,3),(19,2),(48,0),(0,0)))
check("set b to 3 then set a to -8 then subtract b from a",-11,
      encoded((16,3),(2,1),(16,-8),(2,0),(32,0),(34,1),(48,0),(0,0)))

first = ["add {a} and {b}", "subtract {b} from {a}", "multiply {a} by {b}",
         "divide {a} by {b}", "{a} mod {b}"]
rest = ["add {}", "subtract {}", "multiply by {}", "divide by {}", "mod {}"]

def arithmetic(op,left,right):
    if op in (3,4):
        if right == 0:
            raise ZeroDivisionError
        if left == -32768 and right == -1:
            raise OverflowError
        q = abs(left) // abs(right) * (-1 if (left < 0) != (right < 0) else 1)
        value = q if op == 3 else left - q * right
    else:
        value = (left + right,left - right,left * right)[op]
    if not -32768 <= value <= 32767:
        raise OverflowError
    return value

def sequences():
    for length in (1,2,3):
        for operations in itertools.product(range(5),repeat=length):
            for operands in [(13,-4,3,-2),(-19,6,-3,4),(7,0,0,0),
                             (-32768,-1,1,3),(32767,2,-1,0)]:
                line = first[operations[0]].format(a=operands[0],b=operands[1])
                for op,value in zip(operations[1:],operands[2:]):
                    line += " then " + rest[op].format(value)
                raw = encoded((16,operands[0]),
                              *((17+op,value) for op,value in zip(operations,operands[1:])),
                              (48,0),(0,0))
                value = operands[0]
                try:
                    for op,right in zip(operations,operands[1:]):
                        value = arithmetic(op,value,right)
                except OverflowError:
                    value = "OVERFLOW"
                except ZeroDivisionError:
                    value = "DIV BY ZERO"
                yield line,raw,value

for line,raw,value in sequences():
    check(line,value,raw)
print("All 155 ordered operation sequences, five value sets each: 775 exact bytecode/results")
for line in ["","n plus 1","add 1 and 2 3","add 1 and 2 then add 3 then add 4 then add 5",
             "add 1 and 2 then divide","not add 1 and 2","add 1and 2",
             "set a to 2 then set a to 3 then add a and 4",
             "make a program that adds two numbers then add a","add --1 and 2"]:
    p,calls = check(line,"SYNTAX ERROR")
    assert calls == 0, line
check("add 32768 and 0","OVERFLOW")
check("add -32769 and 0","OVERFLOW")
check("add -32768 and 0",-32768)
check("add 32767 and 0",32767)
check("add 1 and 2".ljust(95),3)
check("add 1 and 2".ljust(96),"FULL")

class Console:
    def __init__(self, now=0):
        self.ui,self.keys,self.now = UI(),Keys(),now

    def sample(self,key,ms):
        for _ in range(ms // 5):
            self.now += 5
            event = cpu.keys_sample(c.byref(self.keys),key,self.now)
            if event:
                cpu.ui_key(c.byref(self.ui),event,self.now)
            cpu.ui_tick(c.byref(self.ui),self.now)

    def press(self,key):
        self.sample(ord(key),25)
        self.sample(0,25)

    def keys_for(self,text):
        groups = ("0","1-","abc2","def3","ghi4","jkl5","mno6","pqrs7","tuv8","wxyz9")
        for char in text:
            if char == " ":
                self.press("*")
                continue
            key = next(str(i) for i,g in enumerate(groups) if char in g)
            for _ in range(groups[int(key)].index(char)+1):
                self.press(key)
            self.press("B")

    def display(self):
        d = Display()
        cpu.ui_display(c.byref(self.ui),c.byref(d))
        return d.cells[:16].rstrip(),d.cells[16:].rstrip(),d.cursor

    def enter(self,line):
        self.keys_for(line)
        self.press("#")

con = Console()
con.sample(ord("2"),5)
con.sample(0,5)
assert con.display() == (b"",b"",0)
for key in "23B3*12222*2663*5555":
    con.press(key)
assert con.display()[:2] == (b"add 12 and 5",b"")
con.press("#")
assert con.display()[:2] == (b"RESULT",b"17")
con.enter("for my homework i need a program that adds two numbers and doubles the result")
assert con.display()[0] == b"ENTER A"
con.enter("x")
assert con.display()[:2] == (b"ERROR",b"INVALID VALUE")
con.press("C")
con.enter("7")
assert con.display()[0] == b"ENTER B"
con.enter("5")
assert con.display()[:2] == (b"RESULT",b"24")
con.enter("make a program that adds two numbers then bad")
assert con.display()[:2] == (b"ERROR",b"SYNTAX ERROR")
con.press("A")
assert con.ui.line.endswith(b"ba")
con.press("C")
con.enter("divide 12 by 0")
assert con.display()[:2] == (b"ERROR",b"DIV BY ZERO")
con.enter("1 plus 2")
assert con.display()[:2] == (b"RESULT",b"3")
calls = con.ui.calls
con.press("D")
con.enter("2")
con.enter("9")
assert con.display()[:2] == (b"RESULT",b"22") and con.ui.calls == calls
con.press("D")
con.press("D")
assert con.display()[:2] == (b"",b"")
reset = Console()
reset.press("D")
assert reset.display() == (b"",b"",0)
reset.keys_for("1234567890" * 9 + "12345")
assert reset.display()[:2] == (b"4567890123456789",b"0123456789012345")
reset.press("2")
assert reset.display()[:2] == (b"ERROR",b"FULL")
reset.press("A")
assert reset.ui.length == 94
reset.press("2")
assert reset.ui.pending
reset.press("A")
assert not reset.ui.pending and reset.ui.length == 94
roll = Console((1 << 32) - 100)
roll.press("2")
roll.press("2")
assert roll.display() == (b"b",b"",0)
roll.sample(0,800)
assert roll.ui.line == b"b"
roll.sample(255,25)
roll.sample(ord("2"),40)
assert roll.ui.line == b"b" and not roll.ui.pending
roll.sample(0,25)
roll.press("2")
assert roll.ui.pending == ord("2")
print("Timed keypad, display and saved-program lifecycle passed")


# Pack one edge-value set per sequence for a separate AVR acceptance image.
with (root / "host" / "target_cases.h").open("w") as target:
    target.write("typedef struct { const char *line; const uint8_t *code; "
                 "uint8_t length, status; int16_t value; } TestCase;\n")
    rows = []
    for i, (line, raw, result) in enumerate(sequences()):
        if i % 5 != (i // 5) % 5:
            continue
        target.write(f"static const char line{i}[] FLASH = {json.dumps(line)};\n")
        target.write(f"static const uint8_t code{i}[] FLASH = {{{','.join(map(str,raw))}}};\n")
        status = {"OVERFLOW":3,"DIV BY ZERO":4}.get(result,7)
        value = result if status == 7 else 0
        rows.append(f"    {{line{i},code{i},sizeof code{i},{status},{value}}}")
    target.write("static const TestCase cases[] FLASH = {\n" + ",\n".join(rows) + "\n};\n")
