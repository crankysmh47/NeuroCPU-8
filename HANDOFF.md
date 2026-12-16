# NeuroCPU-8 lab handoff

The two ATmega328P images in [release](release/) are ready for a standard Uno R3 bootloader. Keep the diagnostic HEX for checking wiring. The offline transfer ZIP includes the source, generated model, both builds, AVR-GCC and AVRDUDE archives, and the original Uno USB driver files.

## Studio 7 build and USB upload

1. Extract the transfer ZIP to a local folder. Open `NeuroCPU8.atsln` in Atmel Studio 7. Select **Diagnostic | AVR**, confirm **ATmega328P** in project properties, and use **Build ? Clean Solution**, then **Build ? Rebuild Solution**. The expected output is `Diagnostic\NeuroCPU8.hex`. For the application repeat with **Release | AVR**, which writes `Release\NeuroCPU8.hex`. Studio's build output should show AVR-GCC at `-Os`, `F_CPU=16000000UL`, and separately assembled `infer.S` and `vm.S`.
2. The verified prebuilt alternatives are `release\diagnostic.hex` and `release\final.hex`. On Windows, extract the AVRDUDE archive in the supplied `tools-local` folder to get `tools-local\avrdude\bin\avrdude.exe` and its matching `etc\avrdude.conf`. If rebuilding outside Studio, extract AVR-GCC in the same folder and run `powershell -ExecutionPolicy Bypass -File build.ps1` at the project root. Neither build needs Python or a network connection.
3. With the bare board attached, find its new COM port in Device Manager and close any serial terminal. Windows ordinarily supplies the USB serial driver. If the genuine Uno appears without one, use Device Manager's **Update driver ? Browse my computer** and select `tools-local\uno-driver`. Identify the actual USB bridge before installing a driver for a clone.
4. In PowerShell at the project root run the command below, replacing `COM5`. Wait for the write and flash verification to complete. Use the same arguments under **Tools ? External Tools** with the full executable and file paths if uploading from Studio. For final upload replace `diagnostic.hex` with `final.hex`, or point to the corresponding Studio build.

```powershell
& .\tools-local\avrdude\bin\avrdude.exe -C .\tools-local\avrdude\etc\avrdude.conf -p m328p -c arduino -P COM5 -b 115200 -U "flash:w:release\diagnostic.hex:i"
```

## Hardware and wiring

Use a 5 V, 16 MHz **Uno R3 with ATmega328P** and a USB data cable, a bare HD44780-compatible LCD1602 with soldered header, a 4?4 keypad, breadboard and jumpers, a 10 k? contrast pot, a suitable backlight resistor (start with 220?330 ?), and a 100 nF supply bypass capacitor. A multimeter is useful for identifying keypad pairs. Unplug USB before wiring or changing connections.

| Signal | Uno connection |
|---|---|
| LCD 1 VSS, 2 VDD | GND, +5 V |
| LCD 3 VO | Pot wiper. Outer legs to +5 V and GND |
| LCD 4 RS, 5 R/W, 6 E | D6 (PD6), GND, D7 (PD7) |
| LCD 7?10 DB0?DB3 | Leave open |
| LCD 11?14 DB4?DB7 | D2?D5 (PD2?PD5), in order |
| LCD 15 A, 16 K | +5 V through suitable backlight resistor, GND |
| Keypad rows R1?R4 | D8?D11 (PB0?PB3), top to bottom |
| Keypad columns C1?C4 | A0?A3 (PC0?PC3), left to right |
| D13/PB5 | Onboard diagnostic LED |
| D0/D1 | Leave externally unconnected for USB serial and bootloader |

Put 100 nF across LCD VDD and GND near the header. Confirm LCD labels and keypad tail order before powering. Timer1 generates the 1 ms editor timebase. USART0 transmits diagnostics, bytecode, results and numeric error status at **9600 baud, 8N1**. Opening the terminal may reset the Uno and clear the saved program.

## Measured software results

| Image | Application flash | Static SRAM |
|---|---:|---:|
| Final | 9,088 B (.text + .data) | 386 B (.data + .bss) |
| Diagnostic | 5,268 B (.text + .data) | 49 B (.data + .bss) |

The trained model is a bias-free 76-input positional one-hot MLP with 24 ReLU units and seven output scores. It uses 19 token IDs including padding, four positions and 1,992 bytes of INT8 weights. It scored **19/19** on the supported normalized forms after fitting on the full grammar. An infix-wording holdout scored **1/5** before the final refit. The language is a restricted hybrid grammar and neural classifier. The model's selected class drives the opcode and whether the first expression swaps operands.

- Host C matched all 19 Python score vectors exactly and passed 775 independent bytecode/result cases covering all 155 ordered operation sequences with five value sets each. Golden cases, invalid bytecode and malformed text, signed arithmetic, bounds, timed keypad editing, LCD wrap, reset and saved-program reruns passed.
- simavr matched all 19 exact inference vectors in the diagnostic image. A separate AVR acceptance image passed all 155 ordered sequences with rotating edge-value sets. The final image ran keypad-to-LCD demonstrations with real AVR GPIO and UART instructions. The diagnostic image echoed all 16 keys and toggled D13. The lowest observed final stack pointer was 0x831, leaving about 1,455 B between static data and the stack in those simulated runs.
- A clean build from a different source directory reproduced both HEX hashes, and another training run reproduced the model export byte for byte. See the evidence in [release](release/). Atmel Studio 7 was unavailable on the build machine. Its project configuration and physical upload remain to be checked in the lab.

## Lab validation

1. Upload diagnostic to the bare Uno. Verify D13 toggles every 500 ms and serial displays `SELF TEST PASS`. Unplug, connect the LCD, then power up and adjust contrast until both diagnostic rows are readable.
2. Unplug again and connect the keypad. Verify all 16 keys echo on both LCD and serial. Resolve swapped rows or columns by continuity before uploading final.
3. Upload final. Cold-start and enter `add 12 and 5` for 17, then enter `add 12 and 5 then multiply by 3` for 51. The first command's physical taps are `2 3 B 3 * 1 2222 * 2 66 3 * 5555 #`.
4. Enter `make a program that adds two numbers`, submit 7 and 5 for 12, then press D and submit 2 and 9 for 11. Try `subtract 5 from 12`, `divide -7 by 3`, and `divide 12 by 0`, then correct a malformed line with A. Confirm reset clears the saved program. Repeat the demonstration on standalone USB power.
5. Check the real LCD timing, matrix contacts and serial connection. If target stack measurement is required, use a lab debugger or a temporary stack-canary build and exercise a three-clause command, stored-program input prompts and runtime errors. The physical target goal is at least 256 B untouched. Record the result with the board and wiring photos.

From the repository root, reproduce the host tests with `python tests/test.py` using GCC on PATH, and re-export with `python train/train.py`. For AVR acceptance run `build.ps1 -Acceptance` after the host tests, then `sh tests/simulate.sh` from Linux or WSL with a C compiler and libsimavr-dev. Set `SIM_PREFIX` if the simavr libraries were extracted to a local prefix. Hardware references are in [BUILD_PLAN.md](BUILD_PLAN.md).
