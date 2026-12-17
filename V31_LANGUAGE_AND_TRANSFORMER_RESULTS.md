# V3.1 language and transformer results

**Level 1 reproduced with a new INT8 transformer and expanded target parser. Levels 2 and 3 missed. V3.2 was not started.** The guarded bench build runs the original language plus verified expanded forms. The wider research build routes the new bounded panel to the neural model, but produces too many wrong answers to recommend flashing. Keep the verified V1 and V3.0 packages.

## Baselines, data and evaluation

V3.0 at `9873149bde4820db4ec1176405c062ec2acbda3f` was tagged `v3.0-simverified`. Its three supplied artifact hashes matched. The integer ablation harness reproduced **19/19 original, 13/19 with uniform attention and 4/19 with attention output disabled**. The four historical T4/T5 checkpoints for seeds 336 and 451 use different tokenizer configurations and are listed as historical. They were not loaded for training or export. V3.1 stores and checks dataset and tokenizer hashes, architecture, stage, seed, checkpoint parent, source revision and source hash, quantization and manifest identity. [Baseline audit](v31/baseline-audit.json)

The existing WSL NInfer instance served Qwen3.8-27B for **128 batches in 555.6 seconds**. There were **7,556 generated lines** and 6,747 rows passing the generation screens, including duplicates. Before the corpus filter there were **5,549 unique prose examples and 197 unique blind-reviewed labeled commands**. The post-filter total was **5,737 unique new Qwen examples** across the two categories. This is about 10.3 accepted unique examples per wall second including both lanes. Prose passed format and overlap checks. Command labels were screened by blind relabeling with the same model. Neither number should be interpreted as independent verification of every sentence's meaning. Trusted arithmetic templates, symbolic contrastive pairs, asymmetric numeric tests and independent bytecode expectations provide separate checks. [Generation checkpoint](v31/qwen.jsonl) ? [Corpus counts](v31/corpus-summary.json)

The supervised corpus has **11,443 distinct clauses and 7,498 skeletons**. The MLM banks contain 2,648 grammar, 3,199 terminology and 11,226 instruction records, with **16,887 distinct records across banks**. The requested 160,000-record pretraining and 30,000?50,000 supervised scales were not reached. No numerical padding was counted as linguistic diversity. Corpus filters removed normalized collisions and near matches to held-out clause skeletons. Program and continuation templates used in development are shared deliberately in composition regressions. The benchmark was frozen before training. Its SHA-256 is `1983e7e4f262cba176d6b7dbacf9ddc3ba819495988c9cef87b9dfc6242ad21c`.

The independent bounded panel contains **34 valid base constructions and 748 valid trials** (68 standalone, 170 context, 510 composition), plus **340 invalid trials** built from ten mutation schemes. There are five additional challenge families, five validation and five calibration constructions (ten numeric trials each), and **108 program regressions from nine program forms**. These are manually authored synthetic templates with generated numeric bindings. The plan's targets for independent base families, reusable and direction constructions were not met. Wrappers, tails and numeric trials are not counted as new underlying language families. [Frozen manifest and oracle](v31/bench.py)

## Curriculum and model comparison

Real masked pretraining ran grammar, terminology and instruction stages with dynamic masking, followed by contrastive and equivalence stages using stable operand identities. On seed 451 the final masked-token accuracy in those three training banks was **4.3%, 8.6%, and 26.2%** respectively. The matched 5,000 versus 16,887-record masking trial reached **11.6% vs 22.0%** masked-token accuracy and **2/5 vs 3/5** downstream validation. These are small experimental measurements, not coverage of all mathematical English.

| Matched run | Validation, seeds 336 / 451 / 922 | Mean out of 5 |
|---|---|---:|
| T1 supervised only | 4 / 4 / 4 | 4.00 |
| T2 staged MLM then supervised | 3 / 5 / 4 | 4.00 |
| T3 MLM plus contrastive/equivalence | 3 / 4 / 4 | 3.67 |
| T4 full curriculum | 3 / 3 / 3 | 3.00 |
| T5 custom teacher with supervised initialization | 5 / 4 / 3 | 4.00 |
| T6 custom teacher with curriculum | 4 / 4 / 5 | 4.33 |

MLM helped one seed and hurt one. It gave no mean validation gain over supervised training, but raised mean calibration from 1.67/5 to 3/5. The selected T2 seed 451 got 5/5 validation and 3/5 calibration before specialization. Contrastive retrieval was 4/6, 4/6 and 6/6 on the tiny training probe. Direction accuracy after supervision was 3/3 for the matched T1?T6 students on the validation direction subset, so there was no measured directional gain there. Early stopping retained checkpoints based on validation scores and loss.

The custom **558,592-parameter teacher** reached 5/5 validation and 4/5 calibration. Distillation improved the curriculum students versus their own T4 checkpoints on the five-form validation set. Locally fine-tuned BERT-Tiny at revision `30b0a37ccaaa32f332884b96992754e246e48c5f` reached 5/5 and 5/5. Its distilled student improved 3/5 to 4/5 on validation and stayed at 2/5 on calibration. These small changes do not establish a reliable generalization gain. [Training and seed ledger](v31/training.json) ? [BERT distillation](v31/bert-distillation.json)

The matched 224-token architecture screen scored 4/5, 5/5, 3/5, 5/5 and 3/5 for widths/depths **16?1, 24?1, 16?2, 24?2 and 32?1** respectively. The **24?1** screen had the best paired validation/calibration scores (5/5 and 4/5). Depth was not a consistent gain. The selected deployable configuration remains **16?1, two heads, FFN 32**, pretrained and specialized, then trained with fake quantization and exact-integer forward logits. The larger screens were PC-only, and a separate advanced V3.2 branch was not justified.

## Language and reliability

The actual AVR parser accepts complete lexical structures with signed literals, ordered operand markers, explicit clause boundaries, request wrappers and the existing V1 assignment and program path. The same V3.1 model runs legacy and novel clauses. The structural tables have no opcode or direction labels. Unrecognized or unconsumed syntax is rejected. New literal forms and reusable requests are documented in [language.json](v31/language.json). Expanded clauses do not add assignment forms beyond V1. The guarded build enables the predeclared development inventory plus its allowed contexts, continuations and reusable forms. The wider image includes the frozen research structures.

| Test on the V3.1 manifest | V1 | V3.0 | V2.2 GRU | V3.1 wide | V3.1 guarded |
|---|---:|---:|---:|---:|---:|
| Bounded exact bytecode / 748 | 0 | 0 | 337 | 374 | 0 |
| Bounded correct execution / 748 | 0 | 0 | 338 | 381 | 0 |
| Invalid rejected / 340 | 340 | 340 | 286 | 340 | 340 |
| Silent wrong, bounded valid trials | 0 | 0 | 19 | 220 | 0 |
| Reusable regression correct / 108 | 8 | 8 | 8 | 108 | 108 |
| Open challenge correct / 5 | 0 | 0 | 1 | 0 | 0 |

The wider build reached **748/748** valid bounded trials, versus none for V3.0. It achieved **50.9% execution accuracy** and **50.0% family-macro exact accuracy**, with **220/748 silent wrong executions**. For example, `19 reduced by 6` returned 25 instead of 13. The guarded build rejects all 748 wider holds outs because they are outside its narrower supported syntax. That safety result carries **zero wider coverage** and does not pass Level 2. It did pass **1,008 numeric development-inventory trials**, ten prescribed expansion fixtures, and the 108 reusable regressions. Numeric trials use independent bytecode oracles. The guard is a deployment safety decision after wide evaluation. The frozen benchmark remains unchanged. [Wide outcomes](v31/evaluation-wide.json) ? [Guarded outcomes](v31/evaluation.json)

On the 34 held-out standalone clauses the float-to-INT8 audit saw seven decision changes, including four new wrong accepted semantic decisions. Accuracy counts were 16/34 float and 17/34 INT8. Aggregate accuracy therefore concealed individual regressions. All 16 guarded new first-clause forms, nine program forms and 15 continuations matched between float and integer. [Quantization decisions](v31/quant-audit.json)

## AVR verification and resources

The final images contain genuine Q/K/V attention and a CLS readout with Q5 arithmetic. The model has **6,240 INT8 parameters and 6,388 B of neural data** including the alias and softmax tables. The wider build links a larger structural pattern table. A separate diagnostic path compared **1,061 exact intermediate values** for an expanded clause across Python, portable C and AVR, including token IDs, embedding plus position, norms, Q/K/V projections, attention scores, weights, residuals, FFN activations and final logits. The intermediate witness covers one expanded clause, not exhaustive adversarial saturation combinations. All 19 legacy logit fingerprints also matched. The AVR target passed **155 inherited plus nine expanded bytecode/VM cases**, and the host passed all **775** inherited comparisons. Simulator GPIO drove the nine expanded literal/chain commands and a reusable program, with all original keypad, LCD, UART, saved-program, reset and error regressions. The diagnostic witness and UI checks ran on simavr. No new physical-board execution is claimed.

| Image | Flash | Static SRAM |
|---|---:|---:|
| V3.0 final | 13,052 B | 386 B |
| V3.1 wide final | 21,746 B | 386 B |
| V3.1 guarded final | **21,456 B** | **386 B** |
| V3.1 guarded diagnostic | 17,596 B | 53 B |

The guarded final reached SP **0x702**, leaving **1,152 B** between observed minimum SP and static storage, with about 509 B below the initial stack pointer in use. The separate case image reached 0x662. These are observed simulated stack-pointer margins. At 16 MHz, inference measured **28.94 ms median, 39.03 ms p95, 42.44 ms p99 and 43.29 ms maximum** over 19 samples. Submit to LCD measured **105.58 ms median, 175.69 ms p95, 203.55 ms p99 and 210.51 ms maximum** over 14 samples including the 95-character case. These percentiles describe the recorded samples. [Build and cycle logs](release/v31)

## Reproduce and test

Run `python v31/qwen.py --batches 128` with the existing local NInfer server for generation. From a clean experiment checkout, run `python v31/fit.py`, `python v31/qat.py`, `python v31/emit.py` and `python v31/trace.py`. The optional local teacher path is `python v31/bert.py` followed by `python v31/distill_bert.py`. Set `$env:NEURO_V31='1'`, run `python tests/test.py`, `python v31/verify.py` and `python v31/inventory.py`, then `powershell -ExecutionPolicy Bypass -File build.ps1 -Language -Acceptance`. In WSL use `RELEASE_DIR=release/v31 SIM_FINAL_MODE=language sh tests/simulate.sh` and an appropriate SIM_PREFIX. Use `-Wide` with `-Language` only for research; the host equivalent sets `NEURO_V31_WIDE=1`. The package script builds and verifies both guarded HEX images in an independently extracted directory.

Use the **guarded V3.1 diagnostic then final HEX** for the next physical experiment. Keep the V1/V3.0 releases for rollback. Follow the [upload instructions](v31/UPLOAD.md) and [original wiring map](HANDOFF.md).
