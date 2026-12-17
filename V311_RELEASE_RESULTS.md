# NeuroCPU-8 V3.1.1 release results

V3.1.1 extends the guarded V3.1 firmware with mixed legacy and expanded clauses, leading contexts, initialized variables, program wrappers and expanded reusable bodies. The AVR transformer still picks the operation and direction. The structural allowlist defines admitted wording and rejects unconsumed instructions. The selected checkpoint is v31/release_model/deploy.pt, seed 451, with masked curriculum, supervised training, specialization and exact-integer Q5 training. It uses one block, width 16, two heads, FF32 and 224 tokenizer entries. Export contains 6,240 INT8 parameters and 6,388 bytes of neural data including lookup tables.

## Verification

| Suite | Result |
|---|---:|
| Original V1 host comparisons | 775/775 |
| AVR bytecode and VM acceptance | 155 original and 14 expanded passed |
| Expanded bounded-form host regression | 69,525 exact bytecode/execution comparisons |
| Additional context and assignment expected-value checks | 8/8 |
| Supported-inventory malformed mutations | 856/856 rejected |
| Exposed V3.1 valid and reusable cases | 748/748 and 108/108 |
| Exposed V3.1 invalid cases | 340/340 rejected |
| Reserved unfamiliar wording | 0/30 exact, all 30 refused before inference |

The exhaustive host regression covers 81 first-clause, 25 reusable and 25 continuation forms with numeric boundary probes and fitting ordered pairs of continuations. Zero silent incorrect executions were observed in the supported regression. The old five-command open challenge also scored 0/5. Raw integer logits would classify 17/30 reserved forms correctly if the guard were bypassed. The firmware leaves them unexecuted. The exposed panel is a regression after its families were added to training. Guarded V3.1 scored 0/748 on that panel and the less restrictive V3.1 research build executed 381/748 correctly with 220 silent errors.

Actual keypad GPIO simulation covers legacy controls, LCD, UART, cold-start, saved-program rerun, invalid replacement, the 95-character limit and mixed arithmetic. Examples include add 12 and 5 then triple the result (51), set a to 4 then increase a by 3 then triple it (21), and a reusable reversed division followed by tripling (12 on 3, 12 and 15 on rerun with 4, 20). See [supported commands](SUPPORTED_COMMANDS.md).

All 131 admitted normalized forms match final scores exactly in Python, portable C and AVR diagnostics. Across those forms the diagnostic also checks 155,656 intermediate values by ordered per-form fingerprints, covering token IDs, embeddings, RMSNorm, Q/K/V, attention scores and weights, residuals, FFN and readout. Fingerprints are compact checks and can theoretically collide. The release-model trusted-form ablation scored 131/131 intact, 50/131 uniform attention, 17/131 disabled attention and 123/131 without positional embeddings.

## Corpus and training

The corpus contains 160,000 distinct text records. They include 122,702 procedural chains, 29,701 instruction records, 2,648 grammar records and 5,288 terminology records. Stage totals overlap. Distinct token sequences within these stages are 122,702, 27,377, 2,472 and 4,894 respectively. The supplement contributed 2,318 prose entries and 108 command entries after filtering. The supervised set contained 35,410 records after tokenization collision handling. Procedural chains formed 76.7% of unique text. The 131 trusted forms are the declared semantic inventory, and neither the 160,000 strings nor the chains are independent linguistic families. Supplement filtering provides a consistency screen and limited curated semantic checks.

All seven runs reached 131/131 exact integer classifications on trusted forms after specialization. The approximately 16,000-record supervised control matched the equivalent 35,410-record seed-451 control. On the reserved wording panel, raw logits gave the following exact semantic scores before applying the grammar guard.

| Training | Seed 336 | Seed 451 | Seed 922 | Mean |
|---|---:|---:|---:|---:|
| Full supervised only | 15/30 | 18/30 | 11/30 | 48.9% |
| Full corpus with masking | 17/30 | 17/30 | 19/30 | 58.9% |

Masking improved the mean raw probe by ten percentage points over three seeds on this small panel. The selected seed scored one case lower than its supervised control, and the raw gain does not carry through the release grammar. No deployed benefit was measured. The firmware uses the already integrated and verified seed-451 masked candidate. [Per-run results](v31/release_model/comparison.json)

## Compiled AVR measurements

| Image | Flash | Static SRAM | Lowest simulated SP |
|---|---:|---:|---:|
| Final | 21,486 B | 386 B | 0x703 |
| Diagnostic | 13,404 B | 56 B | 0x735 |

The final firmware left 1,153 B between observed minimum SP and the top of static storage. The separate acceptance image reached SP 0x65B. At 16 MHz, inference measured 26.59 ms median, 40.20 ms p95, 43.32 ms p99 and 43.33 ms maximum in 34 samples. Submit to LCD measured 123.45 ms median, 161.34 ms p95, 199.95 ms p99 and 209.61 ms maximum in 21 samples. These are simulated measurements on the logged scenarios. Physical verification remains pending.

## Reproduce

1. Export the selected checkpoint with python v31/emit.py and python v31/trace.py.
2. In PowerShell set NEURO_V31 to 1, then run python tests/test.py, python v31/verify.py, python v31/inventory.py, python v31/regress.py and python v31/release_audit.py.
3. Build with build.ps1 -Language -Acceptance using the bundled AVR-GCC directory. Run tests/simulate.sh in WSL with RELEASE_DIR=release/v31, SIM_FINAL_MODE=language and SIM_PREFIX pointing to simavr when installed outside /usr.
4. For training controls, run python v31/release_compare.py --train from the repository root. Control checkpoints go under tools-local.
5. For hardware bring-up, follow the [upload instructions](v31/UPLOAD.md). Flash the diagnostic first, verify all keys, LCD and 9600-baud serial, then load the final image and run the examples above. Preserve V1 for regular use until board testing passes.

The verified V1 and V3.0 tags remain at 936c5209333e9b2f38c41b0305e72f5c1b44176a and 9873149bde4820db4ec1176405c062ec2acbda3f. The prior V3.1 branch remains at b3c04d58872550f97381117ca153f06251df21e8. The original archives remain in their original locations.
