# NeuroCPU-8 V2.2 representation results

**Deploy V1. V2.2 removed the blanket vocabulary gate but failed semantic reliability on both the independent holdout and the bounded deployment subset.** It stayed a PC experiment. V3 remains conditional on passing the GRU and AVR gates.

## Diagnosis and dataset

V2.1 replay reproduced **194/1,080** valid commands reaching the model with 256 entries, **202** at 384, **257** at 512, and **443** at 906. The other 886 valid commands at 256 entries failed exclusively at the unknown-word screen. At that setting the model compiled 172 of the 194 it received. It executed 104 correctly, silently returned incorrect answers for 68, and rejected 22. It also compiled 75 invalid instructions. The vocabulary cap constrained coverage to 18%, while correct execution among commands that passed preprocessing was only 53.6%. The complete vocabulary still lacked dividend, start, join, quantities, factors, recipients, splitting and grouping. [Replayed V2.1 audit](v22/audit.json)

The existing **Qwen3.8-27B / NInfer** installation in WSL Ubuntu generated 80 additional batches in **202.3 seconds**, about **163 unique reviewed templates per minute**. Generation plus blind relabeling gave 551 unique accepted templates before final filters. NInfer ran on the existing loopback API at port 18291 with 4,096 context, two lanes and no thinking. The task's instance was shut down. Generation was targeted toward reversal and invalid requests. The same model relabeled its own outputs in separate prompts, so the agreement is a useful screen with correlated errors. Explicit operand-order checks, ambiguity filters, collision removal, near-match exclusion and the independent bytecode oracle address different parts of the quality problem.

- V2.1 had 15,471 normalized clauses and 6,897 skeletons. V2.2 has **11,313 distinct clauses and 7,349 skeletons** after capping context-heavy families, retaining 541 additional reviewed Qwen clauses, excluding 216 held-out or near-overlap clauses and removing normalized conflicts. It includes 3,514 negatives. The remaining **92 reverse-modulo** examples show continued class imbalance. Case variation or changing numbers did not add training forms.
- The frozen evaluation has **714 valid and 368 invalid final cases**, of which 486 are critical. There are **652 valid family IDs and 368 invalid family IDs**. The final set starts from 49 binary base constructions, plus reusable requests, bounded forms and adversarial structures. Context and operation compositions supply many family IDs, so 652 is not a count of independently authored base sentences. Most family IDs have one numerical trial. Separate validation and calibration have 170 and 162 cases. Examples cover morphology, unfamiliar terms, contextual wrappers, composition, reversed operands, reusable commands, malformed instructions and arithmetic boundaries. The exposed V2.1 final set remains a regression suite.
- Holdout operand direction was audited and the manifest refrozen **before training**. Its SHA-256 is `40c2b805204633ce900abc74be823998c862c49bdea9dcaeeb198e10365c4f48`. Training exclusions use normalized clauses, canonical skeletons and conservative near-match filtering. No missing final vocabulary was manually inserted into training. [Frozen manifest](v22/manifest.jsonl) ? [filtered training corpus](v22/training.jsonl) ? [supplemental generation](v22/qwen.jsonl)

## Representation and calibration

The same corpus, C bytecode verifier and C VM were used for all three tokenizers. Operands become distinct first- and second-occurrence markers and retain their signed values separately. Word runs learned an explicit unknown embedding with token dropout and class-balanced vocabulary selection. Character and greedy subword runs preserved unfamiliar spellings, with deterministic longest-match decoding and a character fallback. Reloaded tokenizer and model checks reproduced the final metrics, and concatenating the character and subword tokens reconstructed every inferable clause.

The test used five word limits from 128 to 512, character embedding/hidden pairs 4/24, 8/32 and 12/48, and five greedy subword limits from 64 to 256. The matched 128-subword flat vs factorized ablation gave 2 vs 33 exact calibration executions out of 115. The factorized second seed gave 30/115. Validation early stopping, class weighting, clipping, label smoothing and the learning-rate schedule were shared. Calibration considered global and per-class margins with an explicit penalty for accepting invalid or silently wrong commands. A new hybrid, QAT and transformer were unnecessary for this comparison. Learning a spelling did not reliably teach its arithmetic meaning.

| PC final operating point | Correct / 714 | Exact bytecode | Family macro accuracy | Invalid rejected / 368 | Silent / 1,082 | Critical silent / 486 |
|---|---:|---:|---:|---:|---:|---:|
| V1 MLP | 0 | 0 | 0.0% | 368 | 0 | 0 |
| Original V2 GRU, calibrated | 3 | 3 | ? | 368 | 0 | ? |
| V2.1 GRU, calibrated | 84 | 84 | ? | 368 | 18 | ? |
| Word 256, GRU-32/12 | **207** | **207** | **28.7%** | 346 | 68 | 28 |
| Character 31, GRU-48/12 | 123 | 123 | 16.4% | 352 | 59 | 31 |
| Factorized subword 128, GRU-32/12 | 114 | 113 | 15.0% | **358** | **35** | **11** |

The **factorized subword GRU** was selected on calibration for its safety-adjusted score, before final scoring. The word GRU had better final coverage. No V1 compatibility fallback fired on the new final set, so the V2.2 final scores are also neural-only results. The selected model recovered 171/1,080 on the exposed V2.1 benchmark versus 104/1,080 for V2.1, but accepted 100/527 invalid requests there versus 75/527 for V2.1.

All new representations reached inference on **700/714 valid commands**. The other 14 failed operand-arity checks. The character and subword tokenizers had zero unknown symbols, while the word finalist used an unknown ID in 706/1,072 valid clauses, without rejecting those clauses for vocabulary. The complete training vocabulary distinguishes 302 valid known-word commands from 412 genuinely unseen-word commands. Word scored **92/302 and 115/412**, character **41/302 and 82/412**, and subword **39/302 and 75/412**, respectively. Known words therefore still left substantial semantic uncertainty.

| Conditional metric after preprocessing | Word | Character | Factorized subword |
|---|---:|---:|---:|
| Raw clause labels / 1,036 | 637 | 523 | 614 |
| Operation correct before direction / 1,036 | 690 | 558 | 709 |
| Noncommutative operation and direction jointly correct / 615 | 403 | 333 | 335 |
| Executed correctly among 700 valid routed commands | 207 | 123 | 114 |
| Compositional executions / 326 | 56 | 14 | 35 |
| Reusable executions / 26 | 2 | 0 | 1 |
| Predeclared bounded language / 33 | 18 | 12 | 12 |

At zero margin the word model executed 354 correctly with 250 silent errors. Subword executed 337 correctly with 206 silent errors. Calibration substantially lowered bad outputs and discarded many correct ones. The selected margin improved invalid rejection to 97.3%, below the 99% gate, and left 11 critical silent errors. On the bounded subset subword handled 12/33 with zero silent errors, so it still lacked enough coverage to justify firmware integration. Subword computed `add up the amounts 19 and 26` as 45, and also incorrectly accepted `show the maximum of the two operands after you add up the amounts 19 and 26` and returned 45. [Per-run calibration curves](v22/selection.json) ? [final metrics and example outcomes](v22/results.json)

## Quantization and AVR feasibility

The INT8 reference uses signed quantized weights, INT32 dot products and biases, Q7 recurrent values, Q12 preactivations and lookup-table gates. The factorized model shares the recurrent state and predicts operation and direction separately. Direction loss applies only to SUB, DIV and MOD. The reference combines the operation score with the appropriate direction penalty using integer arithmetic.

For the selected subword model INT8 changed 56 clause argmax decisions, including 34 direction changes within the same operation. At the calibrated operating point two float-correct commands became rejects, five float rejects became silent wrong executions, and two float silent executions became rejects. Total silent errors rose from 32 to 35. The word model had 14 prediction changes and zero reject-to-silent transitions. The character model had 14 prediction changes and three reject-to-silent transitions. These are PC inference outcomes. Cross-platform recurrent parity remains unmeasured.

| Finalist | Parameters | Estimated neural + tokenizer data | Mean / p95 / max inference steps | Recurrent MACs per step | Analytic live recurrent + normalized input |
|---|---:|---:|---:|---:|---:|
| Word | 7,884 | 9,522 + 2,137 B | 9.4 / 16.4 / 20 | 4,224 | 124 + 96 B |
| Character | 9,888 | 11,814 + 0 B | 44.6 / 81 / 94 | 8,640 | 156 + 96 B |
| Subword | 6,315 | 7,950 + 705 B | 33.5 / 63 / 78 | 4,224 | 120 + 96 B |

The memory schedule streams one token at a time and keeps two hidden buffers, an embedding, and output accumulators. These estimates leave out tokenizer metadata beyond the string table and offsets, compiler locals, interrupt frames, stack and recurrent runtime code. Keeping the known V1 UI static state as a reference adds 386 B before those costs. Even assuming only two AVR clocks per hardware multiply, the longest observed clauses require about **11 ms word, 102 ms character, and 41 ms subword** just for recurrent multiplies. Those are lower bounds, with real loads, accumulation, gates, scans, UART and LCD omitted. No compiled V2.2 flash, SRAM, stack or latency figures exist.

The verified V1 final firmware remains **9,088 B flash and 386 B static SRAM**, with about 1,455 B between the final test's lowest simulated stack pointer and static storage. Its unchanged suite passed **775 host comparisons, 155 AVR cases, and keypad/LCD/UART simulations**. No physical-board claim follows from these simulations. With V2.2 missing all three semantic gates, no experimental AVR archive or transformer branch was produced.

## Reproduce and deploy

From the V2.2 worktree run `python v22/corpus.py` to replay V2.1 and reconstruct the audited corpus, then `python v22/run.py` to score the saved models or fit missing checkpoints. Results and selected checkpoints are on `experiment/gru-v2.2-representation`. The V1 release is still `936c5209333e9b2f38c41b0305e72f5c1b44176a` under `v1.0-verified`. V2 and V2.1 remain at `aa4f9f2` and `bcbe697`. Take the original V1 lab ZIP for the university session.
