# V3 experimental Uno R3 build and upload

This archive is a simulator-verified transformer feasibility build for the ATmega328P Uno R3 at 16 MHz. It uses the V1 physical wiring, controls and supported command grammar. Keep the original V1 lab ZIP and both V1 HEX files as your rollback.

1. If this is a fresh assembly, follow [the original handoff](../HANDOFF.md) for the pin map and electrical checks. On a working V1 assembly, keep the wiring in place.
2. Extract the bundled AVRDUDE ZIP inside tools-local. In Windows Device Manager identify the Uno's COM port and close any serial terminal.
3. From the package root run the command below, replacing COM6 with the actual port. Verify the upload, check the LED blink and test all 16 keypad keys in diagnostic mode. The diagnostic checks 19 integer vectors before reporting SELF TEST PASS at 9600 baud.
4. Repeat with release\v3\final.hex. Try add 12 and 5, subtract 12 from 5, and a reusable program followed by D. If the physical run fails, restore the original V1 final HEX.

```powershell
& .\tools-local\avrdude\bin\avrdude.exe -C .\tools-local\avrdude\etc\avrdude.conf -p m328p -c arduino -P COM6 -b 115200 -U "flash:w:release\v3\diagnostic.hex:i"
```

For a clean Windows build, extract the AVR-GCC ZIP inside tools-local and run `powershell -ExecutionPolicy Bypass -File build.ps1 -Transformer`. The build uses the exported model headers and needs no Python, Qwen or internet connection. The optional `NeuroCPU8-V3.atsln` is the Microchip Studio 7 project. The command-line AVR-GCC build is the measured build.
