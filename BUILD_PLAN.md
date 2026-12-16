# NeuroCPU-8 | Overnight build and university lab guide

**Tonight's goal** is a tested software implementation with a simulated keypad and LCD, reproducible model export, and AVR firmware ready to build in Atmel Studio 7. **Tomorrow's goal** is to verify the board, wire one display and keypad, flash the same code and demonstrate it without a computer.

This is the working specification, replacing the earlier two-display plan. Only [probe.py](probe.py) exists as experimental code at the time of writing. All other filenames, tests and milestones below describe work to do. No hardware, firmware build or final model has been verified.

## 1. What to build

An Arduino Uno R3 with an ATmega328P runs a restricted English programming language offline. Every letter comes from a 4×4 keypad. One 16×2 LCD shows the text being entered, input prompts, errors and results. Stored programs accept fresh values without repeating neural inference. A read-only instruction viewer is optional.

```text
PC tonight     labeled clauses -> train -> INT8 weights + test vectors
                                              |
                                  compiled into AVR flash
                                              |
Uno            keypad -> editor -> syntax and operand extraction
                            |                 |
                            |          neural operation classifier
                            |                 |
                            |          compiler -> bytecode in SRAM
                            |                         |
               LCD <--------+------------------------ VM -> USART TX log
```

Use direct-register AVR C for control, text processing and drivers, with GNU AVR assembly for the neural kernel and VM dispatch/arithmetic. Use a GCC C Executable Project in Atmel Studio 7. No Arduino IDE, Arduino core, LiquidCrystal or Keypad libraries. The [local CS-336 draft, pages 1 and 3](../Project/CS-336_End_Semester_Project_List%20%283%29.pdf) calls for working hardware, two on-chip peripherals, a HEX file and a short report with diagram and pin map. Verify the custom topic and mixed-language approach against any newer instructor instructions.

**Two built-in peripherals** are Timer1 for editor timing and USART0 for transmitting the compiled instructions, results and errors. Both operate in the finished firmware. Keep UART receive disabled in the application. The bootloader uses serial separately during upload. No external timer, clock, second LCD, GPU or computer is needed during use.

## 2. Tonight, without hardware

Work in this order. Save each passing version before adding the next feature. If time runs short, cut the viewer, additional synonyms and decorative screens first.

| Done | Task | Evidence to save |
|---|---|---|
| [ ] | Check the compiler and Python environment. Run the existing probe once. | Tool versions and probe output |
| [ ] | Freeze the examples in section 4 as fixtures. Implement the VM first with hand-written bytecode. | Trace of every instruction and final value or error |
| [ ] | Implement the tokenizer, grammar, model export and integer reference. | Vocabulary, labels, weights, exact scores, independent expected programs |
| [ ] | Link the compiler to the VM and test the portable C core on the PC. | Input → bytecode → result comparisons |
| [ ] | Simulate timed keypad events and two 16-character LCD rows using that same C core. | Full typed demo and rerun with fresh values |
| [ ] | Implement the AVR drivers and assembly. Cross-build now if AVR-GCC is available. | ELF, HEX, map, size report and build log or explicit list of unbuilt targets |
| [ ] | Prepare the diagnostic build, final build and offline lab folder. | Open the copy from another directory and check all relative includes |

### Environment check in PowerShell

```powershell
Set-Location 'C:\sem5\Embedded\esp'
python -c "import numpy, torch; print(numpy.__version__, torch.__version__)"
python .\probe.py
Get-Command gcc,clang,cl,avr-gcc,avr-size,avr-objcopy,avrdude -ErrorAction SilentlyContinue
```

A missing command can mean the executable is outside PATH. Look in the Studio installation or use a standalone AVR-GCC toolchain with avr-libc and binutils. A native C compiler runs the PC tests. AVR-GCC produces firmware. If only a native compiler is available, finish the portable tests and flag AVR compilation as the first lab task. A host pass alone cannot verify assembly, flash addressing, timing or wiring.

### Suggested source layout

```text
esp/
  BUILD_PLAN.md             this guide
  probe.py                  exploratory baseline only
  train/                    generator, training, export, independent oracle
  generated/                model.c, model.h, token IDs, golden vectors
  core/                     editor, parser, compiler, UI, common types
  reference/                portable C inference and VM for host comparisons
  avr/                      main.c, board.h, lcd.c, keypad.c, timer.c, uart.c
                            infer.S, vm.S
  host/                     mock clock, keypad events, LCD renderer, test main
  tests/                    commands, expected bytecode, errors, timed events
  release/                  diagnostic and final builds, logs, wiring notes
```

Use one source of truth for token IDs, class IDs and opcode constants. Generate them with the weights. Compile one implementation of each inference and VM function per target. Keep all register access and AVR headers outside the portable core. Use fixed-width integer types since AVR and PC integer widths differ. A host display is simply two padded rows of 16 characters plus a cursor. Feed the editor (key, press/release, milliseconds) events so tests can advance time instantly.

## 3. Single input method and display

Use a standard keypad labeled as below. Each short press advances through the characters on its key. Digits are included in the same cycle. There is no alphabet/numeric toggle, word insertion, preset command or serial command entry.

| Column 1 | Column 2 | Column 3 | Column 4 |
|---|---|---|---|
| **1** → 1 or minus | **2** → abc2 | **3** → def3 | **A** backspace |
| **4** → ghi4 | **5** → jkl5 | **6** → mno6 | **B** commit letter or digit |
| **7** → pqrs7 | **8** → tuv8 | **9** → wxyz9 | **C** clear entry |
| **Star** space | **0** → 0 | **#** submit | **D** rerun program |

Key 1 cycles through the digit 1 and ASCII hyphen. Type variable a with 2 once and b with 2 twice. Physical A and B are controls.

- Scan a complete matrix every 5 ms. Require 20 ms of stable press and release. Emit one event per press. Ignore simultaneous presses until all keys are released.
- Show a pending character immediately. A repeat of the same key within 750 ms cycles it. A different key, B or expiry commits it. B inserts no space. A removes the pending character first, otherwise the last committed character. C cancels the current line without deleting the stored program.
- Star commits and appends one space. Hash commits and submits. D works only from an empty editor or result/error screen. At a runtime prompt hash submits one signed value, C clears that field and D cancels the run. Accept only an optional leading minus and digits after composition. Use the same tap cycles at prompts.
- After a result, a character key begins a fresh line and retains that first keystroke. After a syntax error, A returns to the existing line for correction. Never silently truncate a line exceeding 95 characters including the pending character. Show FULL and allow deletion.
- On the LCD show the last 32 characters across the two rows in reading order. Pad short rows with spaces and explicitly set the second line address. Keep the pending letter visible with the cursor. Refresh only changed cells. Keep the complete line in RAM.
- Optional viewer after a result only. B opens the first instruction, B advances, A steps back and # exits. Display one decoded instruction at a time from the existing bytecode. Do not store a second text listing. Skip this feature until all required tests pass.

**First end-to-end key test** for "add 12 and 5". Each group of repeated digits is tapped quickly. Spaces between groups below are visual separators. Only the star key enters a space.

```text
2 3 B 3 * 1 2222 * 2 66 3 * 5555 #
```

The B between the two d characters prevents them from becoming e. Expected LCD states include the following.

```text
add 12 and 5

RESULT
17

ENTER A
7

ERROR
DIV BY ZERO
```

## 4. Language and expected behavior

Accept up to 95 ASCII characters plus a NUL terminator. Lowercase and collapse spaces. Optional commas and final punctuation may be stripped in host fixtures. Every command must also work with no punctuation. Preserve the original editor buffer for corrections. Recognize only the forms below. Reject unknown words, negation, extra numbers and incomplete clauses.

| Construct | Supported forms |
|---|---|
| Optional context | "for my homework" and "please" at the start |
| Program request | "make a program that" or "i need a program that" followed by an operation on "two numbers" |
| Assignments | "set a to 20 then" and/or "set b to 3 then" before an immediate expression, once per variable |
| First expression | add X and Y, subtract X from Y, multiply X by Y, divide X by Y, X mod Y |
| Infix alternatives | X plus Y, X minus Y, X times Y, X over Y |
| Continuations | add X, subtract X, multiply by X, divide by X, mod X, double the result |
| Reusable inputs | add, subtract, multiply or divide two numbers. Use A op B in prompt order. |

Normalize adds, subtracts, multiplies, divides and doubles to their base forms. X and Y are signed decimal literals or initialized variables a and b. For the first release restrict reusable continuations to literals and doubling. Parse a complete first expression before treating "and" as a separator. Allow "then", "and then" or "and" followed by a valid continuation. Execute left to right, up to three arithmetic clauses. Assignments do not count toward the three. No implicit precedence, free-form prose, branches, loops or persistent storage.

### Golden cases to write before implementation

| Command | Required behavior |
|---|---|
| add 12 and 5 | 17 |
| add 12 and 5 then multiply by 3 | LOAD 12, ADD 5, MUL 3, OUT, HALT → 51 |
| subtract 5 from 12 | 7 |
| subtract 12 from 5 | -7 |
| set a to 20 then subtract 3 from a then mod 5 | 2 |
| divide -7 by 3 | -2 |
| -7 mod 3 | -1 |
| make a program that adds two numbers | Prompt A and B, then show their sum |
| for my homework i need a program that adds two numbers and doubles the result | A=7, B=5 → 24. Press D, A=2, B=9 → 22. Inference count unchanged on rerun |
| divide 12 by 0 | DIV BY ZERO |
| add 32767 and 1 or divide -32768 by -1, tested separately | OVERFLOW |
| add a and 1 without an assignment | UNSET VARIABLE |
| add 12 minus 5, divide 12 by, subtract from 5, multiply multiply 5, each separately | SYNTAX ERROR and no execution |

Never accept a partial parse. Keep the last successfully compiled reusable program across immediate calculations and failed submissions. Clear all runtime registers for every run. Power loss or reset clears stored bytecode.

## 5. Neural model and execution contract

The baseline in probe.py has 2,400 bytes of INT8 weights. It correctly classified 13 of 13 small held-out valid clauses and failed to reject all four malformed examples. It does not implement a full parser, final export or device inference. Do not ship its templates unchanged.

1. Generate normalized clauses from section 4. Replace literals and bound variables by operand tokens while preserving their values and order separately. Keep operation words and "from" distinct. Recognize program mode before removing context. Separate examples by wording before training. Changing only numbers does not test linguistic generalization.
2. Validate vocabulary, complete clause shape, operand count and variable initialization before inference. Use the model to choose ADD, SUB, RSUB, MUL, DIV, MOD or DOUBLE. Reject ties, illegal class/shape pairs and unsupported requests. RSUB reverses the two operands. DOUBLE lowers to MUL 2. Never default an unknown word to a valid token.
3. Train one bias-free positional one-hot → 24 ReLU units → 7 output model on the PC. Start with four token positions after normalization, including e.g. "subtract n from n". Use a fixed vocabulary of at most 48 tokens. Skip empty positions. This gives at most 4 × 48 × 24 + 24 × 7 = **4,776 weight bytes**. No LLM, external corpus or GPU is required.
4. Quantize each matrix separately with round(127 × weight / max_abs), clipped to [-127,127]. Fail export for a zero matrix. Save the random seed, vocabulary, class order, shapes, quantized tensors and expected integer scores. Use positive per-matrix scales and no biases. Argmax then needs no floating-point rescaling.
5. Store first-layer rows in flash indexed by (position × vocabulary_size + token_id). Sum up to four signed rows into 24 int16 values, apply ReLU and compute seven signed int32 dot products. The maximum hidden value is 508 and maximum absolute score is 1,548,384. Use signed 16-by-8 multiplication with a wide result. On AVR, promote before multiplying in C. Store weights once in PROGMEM and read through LPM or pgm_read_byte with signed conversion.
6. Compare every supported normalized form against an independently written semantic oracle. Require exact integer scores across Python, portable C and AVR testing. Keep any genuinely unseen paraphrase results separate. A grammar can solve this narrow domain by itself, so describe this honestly as a hybrid classifier and compiler.

### Bytecode

Use an implicit signed 16-bit accumulator R, variable slots A=0 and B=1, and three bytes per instruction. Byte 0 is the opcode. Bytes 1 and 2 are a little-endian signed literal or a slot ID with high byte zero. Unused bytes must be zero.

| Hex opcode | Meaning |
|---|---|
| 00, 01, 02 | HALT, IN slot, STORE slot |
| 10, 11, 12, 13, 14, 15 | LOAD, ADD, SUB, MUL, DIV, MOD with literal |
| 20, 21, 22, 23, 24, 25 | Same operations with slot |
| 30 | OUT R |

Compile into a separate 96-byte scratch buffer. Verify ≤32 instructions, valid slots and initialized reads, OUT and a final HALT. Reject unknown opcodes and stop at the encoded length. Copy a valid reusable program to a separate 96-byte saved buffer. Pause IN until a valid value is entered. Reruns start at the first instruction.

```text
IN A   IN B   LOAD A   ADD B   MUL 2   OUT   HALT
01 00 00  01 01 00  20 00 00  21 01 00  13 02 00  30 00 00  00 00 00
```

Use checked signed arithmetic in [-32768,32767]. Validate decimal magnitude before narrowing. Use int32 intermediates for add, subtract and multiply. Divide toward zero, with remainder sign matching the dividend. Trap zero divisors and the -32768 / -1 overflow pair before division or remainder. Avoid Python floor division for negative reference values. Preserve AVR-GCC call-saved registers and restore r1 to zero after multiplication before returning to C.

## 6. Firmware and tests before leaving home

- Target 16 MHz, F_CPU=16000000UL, -mmcu=atmega328p, -Os and warnings enabled. Keep large constant strings and weights in flash. No heap, recursion, floating point or full printf. Include generated model.c exactly once.
- Timer1 CTC uses WGM12, prescaler 64 via CS11 and CS10, OCR1A=249 and OCIE1A. Enable global interrupts after initialization. Increment a volatile millisecond counter in TIMER1_COMPA_vect. Read a multibyte tick atomically and use unsigned elapsed differences across rollover. Keep LCD writes, serial transmission and computation outside the ISR.
- USART0 TX uses 9600 baud, normal speed, UBRR0=103, 8N1. Log boot status, opcode listing and results/errors. Never wait for a connected host. Use a short log per submission, outside key scanning. Leave D0/D1 free.
- Build a diagnostic configuration using the same drivers. Blink D13 every 500 ms, print a boot line on USART, show both LCD lines, and echo each debounced key to the display. Include a self-test for known model scores and VM results from flash. Keep synthetic events and fixtures out of the final release.
- Aim for ≤28 KiB application flash and ≤1,280 B static SRAM. Check .text + .data for ordinary flash use and .data + .bss + .noinit for static SRAM. Inspect the map for other loaded sections. Leave space for stack and interrupts. Measure high-water use on target and aim for ≥256 B untouched. The standard Uno application limit is 32,256 bytes with 2,048 bytes SRAM.

### Before declaring software ready

- [ ] Compare bytecode and outcomes for 5 + 25 + 125 ordered operator sequences with asymmetric values, negatives and zeros. Include invalid arithmetic. Check the compiler against expected instructions even if two wrong operations could give the same number.
- [ ] Test minimum and maximum values, overflow, extra operands, unknown text, invalid slots, empty input, 95/96 characters and a fourth operation.
- [ ] Drive the editor through press, bounce, release, same-key repeats, timeout, deletion, clear, line wrap, long input and timer rollover. Test the actual key sequence from section 3.
- [ ] Test saving a program, rejecting a bad replacement, running an immediate calculation and rerunning the original with new values. Verify reset clears the program.
- [ ] Compare generated HEX timestamps and size logs after a clean AVR rebuild. Run the self-test in the Studio simulator if available. Record unrun checks explicitly.
- [ ] Pack all source, generated headers and weights, fixtures, this file, any successful builds, AVRDUDE plus matching configuration and USB drivers if needed. Keep a second offline copy. The lab build must never depend on retraining, network access or absolute PC paths.

## 7. Tomorrow's shopping list and wiring

Buy a **5 V, 16 MHz Uno R3 with ATmega328P and working Uno USB bootloader**. Confirm the chip marking and USB connector. An Uno R4 uses a different MCU. Ask for a **bare parallel HD44780-compatible LCD1602 with a soldered 16-pin header**. An I²C backpack needs a different driver and pin map.

| Quantity | Part |
|---|---|
| 1 each | Uno R3, matching USB data cable, LCD1602, 4×4 keypad with 8-wire tail |
| 1 each | Breadboard, 10 kΩ linear potentiometer for contrast |
| 1 pack | Male-to-male and male-to-female jumpers suitable for actual connectors |
| A few | 220–330 Ω resistors for backlight testing, 100 nF bypass capacitor |
| Borrow if available | Multimeter for keypad continuity, spare data cable, USB power bank for offline demo |

Disconnect power before wiring. Connect common ground and check split breadboard rails. Verify the display's printed pin labels and backlight requirements before applying 5 V.

| LCD pin | Connection | MCU port |
|---|---|---|
| 1 VSS, 2 VDD | GND, +5 V | — |
| 3 VO | Pot wiper, outer legs to +5 V and GND | — |
| 4 RS | D6 | PD6 |
| 5 R/W | GND for write-only mode | — |
| 6 E | D7 | PD7 |
| 7–10 DB0–DB3 | Leave disconnected | — |
| 11–14 DB4–DB7 | D2, D3, D4, D5 in order | PD2–PD5 |
| 15 A, 16 K | Backlight + through suitable series resistor to 5 V, − to GND | — |

Place the 100 nF capacitor across the LCD supply near the header. Preserve PD0 and PD1 when writing PORTD. Start with E low. After power stabilizes wait 40 ms, send single nibbles 3, 3, 3, 2 with waits of 5 ms, 150 µs, 150 µs and 150 µs respectively. Then send full commands 0x28, 0x08, 0x01, 0x06, 0x0C high nibble first. Pulse E high for at least 1 µs with stable data. Allow 2 ms for clear/home and at least 50 µs for ordinary commands. Use 0x80 and 0xC0 for row starts. Avoid clearing on every keystroke.

| Matrix line | Uno | MCU | Physical keys |
|---|---|---|---|
| R1 | D8 | PB0 | 1 2 3 A |
| R2 | D9 | PB1 | 4 5 6 B |
| R3 | D10 | PB2 | 7 8 9 C |
| R4 | D11 | PB3 | * 0 # D |
| C1–C4 | A0–A3 | PC0–PC3 | Left to right |

Keypad tail order varies. Map the pairs by continuity with power disconnected, or remap row and column arrays after diagnostic testing. Set columns as inputs with pull-ups. Select one row by driving it low, keep the other rows high impedance and allow settling before reading PINC. Leave D12, A4 and A5 spare. D13/PB5 is the onboard diagnostic LED.

## 8. Atmel Studio 7 and USB upload

1. Create a **GCC C Executable Project** named NeuroCPU8 and select **ATmega328P**. Check the exact suffix. Remove the empty generated main if importing your own. Add the core, generated model and AVR source files through Add Existing Item. Keep host tests and alternative reference implementations out of the final link.
2. Set include paths for core, generated and avr. Define F_CPU=16000000UL consistently, select Release with -Os and check that uppercase .S files use the GCC assembler with preprocessing. Use GNU assembler syntax throughout. Enable HEX generation and a linker map. Clean and rebuild. Locate the actual output .elf and .hex in the build log.
3. Start with the diagnostic configuration. Plug in the bare Uno. Identify its new COM port in Device Manager. Close any serial terminal. A standard Uno USB bootloader can be programmed with AVRDUDE as an external tool. Studio's hardware programmer dialog requires a compatible programmer for that route.
4. In Studio use **Tools → External Tools → Add**. Set Command to the full path of avrdude.exe, enable output capture and put the arguments below in Arguments. Replace the example paths and COM number with the real ones. Alternatively run the same arguments from PowerShell with the executable. Keep the quotes around paths. Select the correct diagnostic or release HEX each time.

```text
-C "C:\tools\avrdude\avrdude.conf" -p atmega328p -c arduino -P COM5 -b 115200 -U "flash:w:C:\lab\NeuroCPU8\Release\NeuroCPU8.hex:i"
```

5. Require a successful write and verification. The example assumes a standard Uno Optiboot bootloader. The firmware log uses **9600** after upload. Never change fuses, bypass signature checks or erase the bootloader to troubleshoot a serial upload. Opening a serial terminal can reset the Uno and clear the saved program.
6. Verify blink and UART before adding parts. Disconnect power, wire the LCD, check both lines and contrast, then disconnect power again and add the keypad. Test all 16 keys. Only after these checks flash the final build. Keep the working diagnostic HEX.

| Symptom | First check |
|---|---|
| No COM port | Data cable, correct USB bridge driver, another port |
| Upload sync failure | Port, terminal closed, D0/D1 free, confirmed Uno bootloader and baud |
| Blocks or blank screen | VO potentiometer, common ground, RS/E, R/W, nibble order and initialization waits |
| Wrong characters or repeated keys | Row/column ordering, pull-ups, release debounce and timer tick |
| PC passes, AVR fails | PROGMEM addressing, signed bytes, intermediate widths, ABI, stack and matching generated files |

## 9. Demonstration and submission

1. Cold boot on standalone USB power. Type "add 12 and 5" on the keypad. Show the entered text and 17.
2. Type "add 12 and 5 then multiply by 3" and show 51.
3. Type "make a program that adds two numbers". Enter 7 and 5 to get 12. Press D and enter 2 and 9 to get 11. Use the instruction viewer only if tested.
4. Type "divide 12 by 0" and show a controlled error. Demonstrate recovery.
5. Save the final HEX, source, measured memory use, model evaluation, photos and test results. Put the block diagram, actual pin map, Timer1 and USART usage, limitations and any deviations from this guide in the report.

**Release condition** is a repeatable cold-start demonstration and zero mismatches on the declared supported test suite. Record live measurements separately from estimates. Do not claim unrestricted language understanding or hardware success from a desktop test.

### Technical references

- [Arduino Uno R3 hardware](https://docs.arduino.cc/hardware/uno-rev3/) and [pinout](https://docs.arduino.cc/resources/pinouts/A000066-full-pinout.pdf) for the board and port mapping.
- [Microchip ATmega328P](https://www.microchip.com/en-us/product/ATmega328P) for the device datasheet, memory, Timer1 and USART registers.
- [HD44780U datasheet, figure 24](https://cdn.sparkfun.com/assets/9/5/f/7/b/HD44780.pdf#page=46) for LCD initialization.
- [Microchip Studio project creation example](https://developerhelp.microchip.com/xwiki/bin/view/products/mcu-mpu/8-bit-avr/peripherals/low-power/8-bit-avr-low-power-example/) for the GCC project workflow. Use the 328P device for this project.
- [Arduino Uno board definition](https://raw.githubusercontent.com/arduino/ArduinoCore-avr/master/boards.txt) for the standard bootloader upload protocol, speed and flash limit.
