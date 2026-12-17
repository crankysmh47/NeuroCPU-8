# V3.1 experimental language firmware

The Uno R3 wiring and keypad controls are the same as V1. Follow the original [hardware pin map](../HANDOFF.md). Keep the V1 and V3.0 packages for rollback. The V3.1 package is a simulator-tested research build.

## Upload

1. Extract the AVRDUDE archive inside `tools-local`.
2. Plug in the Uno and identify its Windows COM port. Close any serial monitor.
3. From the package root, replace COM6 with your port in the command below. Verify the diagnostic image, LCD text, all 16 keypad keys and the serial self-test at 9600 baud.
4. Repeat with `release\v31\final.hex`. Test the commands below. Use `D` to rerun the saved program without new inference.

```powershell
& .\tools-local\avrdude\bin\avrdude.exe -C .\tools-local\avrdude\etc\avrdude.conf -p m328p -c arduino -P COM6 -b 115200 -U "flash:w:release\v31\diagnostic.hex:i"
```

| Input before pressing # | Expected |
|---|---|
| increase 12 by 5 | 17 |
| remove 5 from 12 | 7 |
| find the product of 7 and 8 | 56 |
| divide 3 into 12 | 4 |
| double 12 | 24 |
| triple 12 | 36 |
| halve 12 | 6 |
| increase 12 by 5 then triple the result | 51 |
| take 3 away from 10 then multiply the answer by 4 | 28 |
| make a program that finds the sum of two numbers | Enter 7 and 5 for 12, then D, 2 and 9 for 11 |

The grammar is bounded. The [language specification](language.json) lists syntactic forms considered by the experimental compiler. The results report distinguishes the tested fixtures from independently observed failures and rejections.

## Rebuild offline

Extract the AVR-GCC archive inside `tools-local`. Run `powershell -ExecutionPolicy Bypass -File build.ps1 -Language` from the package root. The build uses exported tables and needs no Python or network access. The optional Studio project is `NeuroCPU8-V31.atsln`.
