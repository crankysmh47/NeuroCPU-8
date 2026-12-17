# NeuroCPU-8 V3 experiment

**Level 1 achieved in simavr. Levels 2 and 3 missed.** The experimental image executes a genuine learned INT8 self-attention block on the simulated ATmega328P. It drives the existing compiler's selected operation and subtraction direction with no V1 model fallback. The production parser uses the V1 dialect. Use V1 for the known hardware deployment and V3 for a separate physical feasibility test.

## Data and experiment boundaries

The V3 manifest was frozen before local generation and training. SHA-256 is `795838c1f5d99fde4862397681c7fc2be7484867bc6463edc1dedf8bfe3beee1`. The new holdout has six bounded and five challenge valid base forms, four numeric trials each, plus five negative families with two trials each. Validation and calibration have 18 trials each on separate families. It is a small synthetic pilot and falls short of the target of 500 valid and 300 negative constructions, 200 critical cases and broad coverage of composed and reusable commands. Those behaviors were exercised separately by legacy regression. No conclusions about unrestricted English follow from this holdout. A pilot scored the frozen cases before the explicit fallback word boundary was added. The benchmark was not used for gradient updates or threshold selection, but the last run is not a fresh unseen rerun to the experimenter.

NInfer used the installed local Qwen3.8-27B GSQ IQ3_XXS artifact in WSL with two concurrent lanes, 4,096 context and thinking disabled. The 24 supplemental batches had 176 blind-review agreements, **156 unique labeled forms before filtering**, and 105.6 summed request-seconds across overlapping lanes. The filtered training corpus has **11,422 distinct clauses across 7,452 skeletons**, primarily inherited from the audited V2.2 corpus. A maximum of 24 tokens including CLS admitted 11,036 clauses. Near-overlap filtering checked clause skeletons against the new manifest. Same-model generation and relabeling do not independently certify labels. The training experiment uses command and operand-language material, rather than achieving the requested large independent grammar and mathematical-explanation budgets. [Manifest](v3/manifest.jsonl) ? [Raw Qwen batches](v3/qwen.jsonl) ? [Training evidence](v3/training.json)

## Training and teachers

Students were initialized from scratch and trained locally on the RTX 5060 Ti. Separate checkpoints preserve random initialization, masked pretraining, contrastive plus equivalence pretraining, supervised training, distillation and QAT. Masked language modeling uses ~15% content tokens and a tied embedding decoder. The contrastive and pairwise equivalence losses use operator, direction and arity/mode as equivalence keys. They are clause-level weak supervision and are not a general symbolic proof of mathematical equivalence. The 24-wide two-block and 32-wide one-block screens used the same 192-token tokenizer. Their validation scores were 12/18 and 10/18. The one-block 16-wide feasibility model minimizes live SRAM while retaining real attention.

| Stage | Seed 336 | Seed 451 | Seed 922 |
|---|---:|---:|---:|
| T1 random initialization then supervised | 18/18 | 12/18 | 6/18 |
| T2 masked pretraining then supervised | 10/18 | 16/18 | 10/18 |
| T3 masked plus contrastive/equivalence then supervised | 16/18 | 14/18 | 2/18 |
| T4 scratch plus custom-teacher distillation | ? | ? | 10/18 |
| T5 pretrained plus custom-teacher distillation | ? | ? | 14/18 |

MLM improved two seeds and hurt one, with **no aggregate improvement** over T1 on these validation trials (36/54 each). Joint operation and direction accuracy on the eight direction-sensitive validation trials per seed was 16/24 for T1, 20/24 for T2 and 20/24 for T3. Contrastive pretraining therefore showed **no additional aggregate gain over MLM** on direction, and its overall score was lower. The custom 554,496-parameter teacher reached 14/18, exceeding T3 for seed 922 only. Its distillation improved that seed, without beating the strongest supervised student. Locally fine-tuned BERT-Tiny reached 18/18. Distilling it into T3 seed 451 left validation at 14/18. The deployment starting checkpoint was T1 seed 336. Schedules here are a small, fixed-epoch pilot and do not implement a full patience-based early-stopping search. [BERT-Tiny checkpoint source](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) ? [Local BERT comparison](v3/bert.json)

The selected checkpoint was separately specialized on 19 V1 clause forms. QAT first used fake quantization, then 24 straight-through updates used the exact integer forward logits. The float and integer versions of the final checkpoint agreed on all legacy winner labels and on all bytecode and outcomes in the two small research panels.

| Independently held-out PC panel | Valid exact and correct | Invalid rejected | Silent wrong executions |
|---|---:|---:|---:|
| V1, bounded / challenge | 0/24 and 0/20 | 6/6 and 4/4 | 0 and 0 |
| Original V2 calibrated GRU, bounded / challenge | 0/24 and 0/20 | 6/6 and 4/4 | 0 and 0 |
| V3 supervised-only, bounded / challenge | 4/24 and 0/20 | 6/6 and 4/4 | 6 and 0 |
| V3 specialized INT8, bounded / challenge | 12/24 and 4/20 | 0/6 and 0/4 | 15 and 7 |

These expanded tests exercise a PC research path. The AVR build retains its V1 syntax screen and does not expose this unsafe expanded interpretation. For example, the PC model interpreted `reduce the number 12 by 5` as 2 rather than 7 and accepted invalid commands. Twelve valid challenge trials exceeded 24 positions. The selected firmware passed `subtract 12 from 5` and the V1 stored-program rerun instead. [Panel outcomes, macro scores, thresholds and direction breakdown](v3/evaluation.json)

## AVR evidence

The encoder is **one block, width 16, two eight-wide heads, ReLU FFN 32**, with learned token and positional embeddings, two pre-RMSNorm gains, residuals and task heads. The research checkpoint has **5,728 parameters**. Export strips unused vocabulary and positional rows for the V1 grammar, leaving **2,672 deployed parameters** and **2,820 bytes** of neural data including the alias table and softmax lookup. The scanner supplies words and ordered operand markers. Firmware uses at most five positions including CLS, while the larger research tokenizer supports 24. The classification heads choose operation and reversed subtraction. There is no V1 MLP in the V3 link.

The attention schedule streams one head, all its keys and then its values, regenerating the embeddings and RMSNorm on demand. Only the final CLS query is computed because no further block consumes the other query outputs. The two heads use learned Q/K/V/O projections. GNU AVR assembly performs the signed flash-weight dot products. Q5 values round to nearest with ties away from zero. Activations saturate to [-127,127]. RMSNorm uses integer square root and an epsilon of one Q5 squared unit, and the softmax table uses a subtracted row maximum and bounded differences. A 32-term projection dot is bounded by 516,128, an eight-term attention dot by 129,032, and each five-token weighted-value sum by 161,925. Accumulators are INT32. The legacy arithmetic VM stays in its original assembly implementation.

| Measured | Final | Diagnostic |
|---|---:|---:|
| AVR-GCC flash (.text + .data) | **13,052 B** | **9,332 B** |
| Static SRAM (.data + .bss) | **386 B** | **49 B** |
| Lowest observed simulated SP | 0x75C | 0x77C |

The final workload left **1,242 B** between the observed minimum SP and static storage. The separate 155-case acceptance image reached 0x707. These are simavr stack observations, not hardware canary measurements. Seven observed inference calls took **24.41 ms median, 29.25 ms p95, 29.26 ms max**. Four submit-to-LCD samples took **125.98 ms median, 199.77 ms p95, 209.15 ms max** at 16 MHz. The longest sample used a 95-character line and three clauses. Its time includes debouncing, compilation, UART and display writes, with typing time excluded. Sample counts are too small to infer a population p95.

All **19 Python/portable C/AVR integer score vectors** matched, including a combined attention-weight and final-residual fingerprint per vector. Individual intermediate projection tensors were not instrumented. All **775 host comparisons and 155 AVR cases passed**. Simulated keypad and LCD tests covered 16-key diagnostic echo, cold boot, signed and chained arithmetic, reusable input prompts and D rerun, a failed replacement, 95-character input, UART output and reset clearing the saved program. [Build, simulator and parity evidence](release/v3)

## Reproduce and test on the Uno

On Windows from the checkout, run `python v3/train.py`, `python v3/qat_exact.py`, `python v3/export.py` and `python v3/evaluate.py`. Optional research steps are `python v3/qwen.py` with the loopback NInfer server and `python v3/bert_teacher.py` for the public local teacher checkpoint. Set `$env:NEURO_V3='1'` for `python tests/test.py` and run `powershell -ExecutionPolicy Bypass -File build.ps1 -Transformer -Acceptance`. Then use `RELEASE_DIR=release/v3 sh tests/simulate.sh` in WSL with libsimavr-dev or the local SIM_PREFIX. The optional Studio project was prepared but not opened in Studio during this experiment.

Use the [experimental V3 upload notes](v3/UPLOAD.md) and [V1 wiring map](HANDOFF.md). Flash the V3 diagnostic image first, check LCD/keypad/serial, then run known V1 commands with the V3 final image. Keep V1 HEX files nearby for rollback. **V3 has not been flashed or physically tested on a board.** The original release, tag and backup remain the deployment reference.

The experimental firmware commit is `536189c`. The offline ZIP was extracted to a separate directory and rebuilt with its bundled toolchain. Both HEX hashes matched. See [clean rebuild and ZIP SHA-256](release/v3/clean-rebuild.txt).
