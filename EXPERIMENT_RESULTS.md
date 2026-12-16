# NeuroCPU-8 V2 experiment

**NO-GO for V2. Take V1 to the university.** The validation-selected V2 candidate executed 192/524 valid final commands correctly (36.6%). That is 32 more than V1, but 58.4 percentage points below the 95% acceptance target. It rejected 320/320 invalid commands and had zero silent incorrect executions at that operating point.

V1 is commit `936c5209333e9b2f38c41b0305e72f5c1b44176a`, annotated tag `v1.0-verified`. Its diagnostic HEX, final HEX and offline ZIP were checked against the supplied hashes. The original checkout is on `main`. All V2 code and evidence belong to `experiment/gru-language-compiler`.

## Data and methods

The [frozen benchmark](experiment/manifest.jsonl) was committed before training. It has 242 validation cases (170 valid, 72 invalid) and 844 final cases (524 valid, 320 invalid). Diff checks found no first-clause skeleton overlap between the novel validation and final sets after replacing literals with placeholders and stripping context. The legacy and number-only splits deliberately reuse V1 language. Continuation clauses are shared for the separate compositional test. The reusable group explicitly includes legacy wording controls. Counts include repeated value trials and should be interpreted alongside family coverage.

Training sampled 25,600 clauses from 128 distinct normalized forms. There were 11,520 binary, 8,261 continuation, 2,219 reusable and 3,600 negative examples. Numeric resampling did not add linguistic variety. The [corpus exporter](experiment/export_corpus.py) attaches an oracle bytecode program, execution result, split and family to each structured example. The 320 invalid and 110 direction probes include ambiguous, contradictory, negated, unsupported and OOV inputs. Local assets included small Qwen checkpoints and a mixed-purpose model cache, with no endpoint listening on the checked local inference ports. Independently authored templates gave controlled labels and family boundaries, so the experiment used no LLM-generated examples.

Both GRUs used the same 98 embedding entries including padding and unknown tokens, 12 output classes and seed 336. Training ran 14 epochs per model on the RTX 5060 Ti. The best validation checkpoint for each configuration occurred after epoch 1. Syntax screening and segmentation operate on surface text, including word order, while replacing numerical operands with a placeholder. The model selects semantic class and direction. The host candidate dispatches verified expanded bytecode through the actual V1 C VM. An explicit V1-first compatibility path handled 160 final cases, including all legacy and new-value controls. Those 160 are excluded from the GRU-only improvement count.

## Measured comparison

| Candidate | Exact validation bytecode, zero margin | Invalid validation rejected, zero margin | Silent wrong validation executions, zero margin |
|---|---:|---:|---:|
| V1 MLP, 1,992 parameters | 0/170 | 72/72 | 0 |
| GRU embedding 12, hidden 32, 5,988 parameters | 105/170 | 56/72 | 30 |
| GRU embedding 16, hidden 48, 11,660 parameters | 75/170 | 56/72 | 60 |

The 32-unit GRU won on validation with fewer parameters, better exact bytecode coverage, and fewer incorrect executions. A validation-only margin sweep selected 16,384 in Q12 units (4.0 logit units) to prioritize rejecting unsafe predictions. On validation that left 15/170 correct, 72/72 invalid rejected and zero silent wrong executions. The failure to meet the coverage target was already apparent before opening the final results.

| Final test metric | V1 | GRU INT8, zero margin | GRU INT8, validation margin |
|---|---:|---:|---:|
| All valid executions correct | 160/524 (30.5%) | 324/524 (61.8%) | 192/524 (36.6%) |
| Expanded block correct, excluding legacy, value-only and arithmetic controls | 10/374 (2.7%) | 174/374 (46.5%) | 42/374 (11.2%) |
| Exact bytecode on valid cases | 160/524 | 322/524 | 192/524 |
| Invalid instructions rejected | 320/320 | 296/320 | 320/320 |
| Silent incorrect executions | 0/844 | 76/844 | 0/844 |
| Wrong numeric results, including results from invalid requests | 0/844 | 75/844 | 0/844 |

The calibrated point adds 32 correct GRU decisions on cases that did not use the V1 path. It safely rejects 332 valid final cases. The zero-margin point accepts 24 invalid requests and sometimes emits wrong bytecode that happens to compute the expected number. The GRU alone got 502/684 valid final clause labels (73.4%) before screening or fallback. The [full metrics](experiment/results.json) give context, direction, compositional and reusable counts separately.

Calibrated successes include `remove -63 from 81` ? 144 and `how many times does 2 go into 21` ? 10. It safely rejected `find the sum of 12 and 5` and `increase 12 by 5`. Reusable coverage remained 10/40, all through V1. The candidate is sensitive to wording distribution and cannot reliably distinguish malformed requests at useful coverage.

## Integer and target evidence

The Python INT8 oracle implements PyTorch's reset, update, new gate order, including the reset multiplication on the recurrent affine candidate with its bias. All gates use the same previous hidden vector. The explicit float recurrence matches the fused PyTorch recurrence within 1e-5 on the declared gate check. The [integer vectors](experiment/int8-vectors.json) record reset and update gates, candidate values, hidden states and logits. Float and INT8 produced the same final aggregate metrics at zero margin.

The selected model uses signed INT8 embeddings at Q5, signed INT8 matrices at Q7, INT32 biases and preactivations at Q12, signed Q7 hidden values in [-127,127] and unsigned Q7 sigmoid gates in [0,128]. Each dot accumulates at most 32 signed products, bounded by 516,128 before shifting. Converting to Q12 shifts the recurrent dot right by two, and the embedding dot needs no shift. Activations use 513 entries per table clipped to [-8,8] at 1/32 increments. Right shifts round to nearest with half ties toward positive infinity. The hidden update uses two weighted Q7 terms, one right shift and saturation. The output is a Q12 dot plus bias. INT8 matrices, biases and byte-packed LUTs total 7,626 bytes before runtime code, vocabulary, alignment and temporary storage. This is a storage estimate, not a linked firmware size.

The early deployment gate stopped before portable C or AVR recurrent inference. No V2 firmware, cross-target parity result, stack margin, latency measurement or deployment ZIP exists. No V2 assembly or memory optimization was benchmarked. V1 retains its compact assembly kernels and flash-resident weights. The inherited 775 host comparisons and 155 AVR cases were rerun successfully, with V1 diagnostic and final GPIO, LCD and UART simulations also passing. The V1 final image is **9,088 B flash and 386 B static SRAM**. Its rerun reached SP 0x831 in the final scenario, about 1,455 B above static storage for that run. These figures apply to V1.

Reproduce from the experimental worktree with `python experiment/benchmark.py baseline`, `python experiment/export_corpus.py`, `python experiment/gru.py --epochs 14`, and `python experiment/fixed.py`. The frozen manifest is hash-checked before training and final evaluation. Keep the V1 lab ZIP and its included handoff for physical validation.
