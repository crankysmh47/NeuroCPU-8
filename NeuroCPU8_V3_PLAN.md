# NeuroCPU-8 V3 | Pretrain and deploy a tiny transformer

**Decision.** Start V3 directly. The GRU experiments remain comparison points. Keep the working V1 firmware available throughout. V3 has two separate goals. First show that an actual quantized self-attention encoder can drive the existing compiler on the Uno. Then establish whether it earns its additional memory and latency by correctly handling more English.

This document is the implementation brief. All V3 results, sizes beyond the explicit parameter arithmetic, and delivery dates remain unverified. Record outcomes in V3_RESULTS.md.

## 1. Start safely and keep the work reproducible

| Item | Location or identity |
|---|---|
| Original checkout | C:\sem5\Embedded\esp |
| Verified V1 | main and annotated v1.0-verified at 936c5209333e9b2f38c41b0305e72f5c1b44176a |
| Previous experiments | aa4f9f2, bcbe697, 693e5e1 |
| V3 starting commit | 693e5e1f36931c53d5a572f06d360c98be321bea |
| V3 branch | experiment/transformer-v3 |
| V3 worktree | C:\Users\Hank47\.codex\worktrees\neurocpu-v3\esp |
| Private repository | https://github.com/crankysmh47/NeuroCPU-8 |

Inspect status, worktrees, tags, branches and remotes first. Resume an existing V3 checkout if present. Otherwise create the branch and worktree from the exact V2.2 commit. Link the new worktree to the chat if the desktop supports it. Copy this file into the new worktree. Keep prior worktrees, the V1 archive, the backup and all unrelated files intact. An untracked .codex-attachments directory was present on main when this was written. Leave it alone. Do not reset, clean, force-push, retag, or merge into main.

Check SHA-256 before and after work in the original checkout.

| V1 artifact | SHA-256 |
|---|---|
| release/final.hex | D71E2350880A217F7FE476BCFF5ED67E9555FC8FEFF496610298223893D7953E |
| release/diagnostic.hex | 495E798DFF4CE71543D9D89AF7A6445CB31BA26E3D6B52B9904C2C5F17AAA94C |
| NeuroCPU8-lab.zip | 699EBC6837C3968B5C8FF065DD4B7CC3544FB6367EEFC9BB3BE012E376C9CE2E |

Read BUILD_PLAN.md, HANDOFF.md, V22_REPRESENTATION_RESULTS.md, NEUROCPU_EXPERIMENT_COMPARISON.md, and the compiler, UI, VM, AVR, build and test sources. Inspect v21/generate.py, v22/generate.py, v22/corpus.py and v22/bench.py. Run inherited tools only in the new checkout. Copy the required ignored toolchain directories or extract them locally. Store V3 data and code under v3/ and builds under release/v3/. Keep shared code changes small. Preserve old evidence. Commit milestones and push only the V3 branch to the existing private remote. Keep caches, local model weights, credentials and large transient artifacts out of Git.

## 2. Preserve the embedded contract

- Uno R3, ATmega328P, 16 MHz, 2 KiB SRAM, standard Uno bootloader. Direct-register AVR C and GNU AVR assembly, Atmel Studio 7 project, AVR-GCC and simavr.
- One parallel LCD1602, one 4×4 keypad, manual multi-tap only. Same pins, editing controls, Timer1 timing, TX-only USART, diagnostic mode and standalone operation. No Arduino libraries, external memory, network or off-board inference.
- Keep 95 input characters plus terminator, at most three arithmetic clauses, A/B assignments, runtime A/B prompts, stored program and D rerun without inference. Preserve documented overflow, zero division, signed remainder, reset and invalid-input behavior.
- Keep the existing three-byte instruction format, bytecode verifier and assembly VM. Never alter a saved program on rejection. Preserve the existing V1 command suite including inflections, context and reversed subtraction.
- The transformer must select semantic operations and direction from linguistic evidence. The parser handles literal extraction, structural boundaries, arity, assignments, program mode and explicit invalid syntax. It must not preselect opcodes by synonym. Log any V1 fallback separately and benchmark with it disabled. The transformer must handle the V1 semantic suite on its own to claim feasibility.

## 3. Freeze the language and evaluation before generating data

Start with arithmetic verbs, expressions, common mathematical nouns, ordinary request wrappers, sequencing and reusable two-input programs. Keep the deployment language finite and documented. Predeclare supported vocabulary, forms, inflections and disallowed ambiguities in a machine-readable specification. Define intended meanings for half, integer division and remainder. Reject ambiguous requests such as an unordered difference unless the direction is explicit.

| Keypad-enterable example | Required outcome |
|---|---|
| add 12 and 5 then multiply by 3 | 51 |
| increase 12 by 5 then triple the result | 51 |
| take 5 away from 12 | 7 |
| decrease 5 by 12 | -7 |
| divide 12 into 60 | 5 |
| find the remainder of 17 divided by 5 | 2 |
| make a program that adds two numbers and doubles the result | 7 and 5 give 24, D then 2 and 9 give 22 |
| divide -7 by 3 | -2 |
| do not add 1 and 2 | Reject before execution |
| show the maximum after adding 1 and 2 | Reject the unsupported request in full |

These are development fixtures and may never be counted as unseen tests. Arithmetic exceptions are expected runtime outcomes, distinct from syntax rejection.

Use a typed program as the source of operand identities, evaluation order, bytecode and expected results. Build an independent oracle outside the deployed compiler. Test asymmetric numbers, negatives, zeros and boundaries. Define canonical instruction order even for commutative expressions. Report exact bytecode and outcome separately.

1. Partition by underlying construction and paraphrase family. Reserve development, validation, calibration and final families in advance. Freeze the independent final manifest and hash before generating or training. Treat all V1–V2.2 benchmarks as exposed regressions.
2. Maintain two separate final panels. The bounded panel tests unseen constructions within the declared dialect. The challenge panel tests unfamiliar terminology, new contexts and open phrasing. Aim for at least 500 distinct valid constructions and 300 distinct negative constructions across the panels. Include at least 200 critical direction, negation, contradiction and unsafe acceptance cases. Report actual independent base-family counts. Avoid counting wrappers or numerical substitutions as new linguistic families.
3. Include composition, reversed operands, context, program requests, minimal pairs, malformed input, extra numbers, invalid operations and long inputs. Use independent human-authored examples when available. Identify synthetic provenance honestly.
4. Exclude family overlaps and near duplicates across partitions, including inherited corpora, pretraining, teacher training and generated data. Audit individual clauses as well as whole sentences. Freeze grouping and similarity rules. Use validation for architecture and checkpoint selection, calibration for rejection thresholds, then lock the candidates before final scoring. Do not mine the final set for fixes.
5. Report per-family macro and per-execution micro results with counts, both panels separately and combined. Show preprocessing coverage, operation and direction accuracy, exact programs, valid rejection, invalid acceptance and silent wrong executions. A numeric answer from an invalid request or wrong program is silent failure even when the number coincides. Publish a first-failure breakdown.

## 4. Build the mathematical English corpus locally

Use Qwen for language generation. Train the deployed encoder from random initialization. A separate larger semantic classifier supplies soft targets later. Only the student ships.

The previous successful setup was WSL Ubuntu, ~/llm/ninfer, Qwen3.8-27B, qwen38-27b-gsq-iq3xxs.ninfer. Inspect the existing scripts and local service before launching. Previous invocation from the NInfer directory was:

~~~sh
./serve.sh --local-only --port 18291 --context 4096 --concurrency 2 -- --no-webui
~~~

Verify the actual model, endpoint and supported options. Reuse persistent loading and the existing batch client. Start with a short throughput and semantic-quality pilot. Cache resumable JSONL, record seeds, prompts, timing and duplicates. Keep inference local. Do not download another large generator, use paid services or terminate unrelated processes. Release resources belonging to this run before GPU training if needed.

Generate from trusted program specifications. Ask Qwen for diverse natural renderings using operand placeholders, a specified direction, allowed word list and length. Generate both application language and simple mathematical English for pretraining. Request adversarial negatives separately. Example batch request:

> Generate 20 distinct short English commands for B minus A. Mention {A} before {B} exactly once each. Use the provided vocabulary. No new operands or unrelated operations. Return one JSON object per line with text and intended expression.

Validate placeholder order, labels, numerical probes, polarity, ambiguity, character set and lengths. Blind relabeling by the same model is a consistency check only. Add deterministic checks, contrastive pairs and spot audits. Discard uncertain samples. Detect contradictory labels after tokenization. Keep provenance, raw text, canonical expression, bindings, family, split and rejection reason.

| Pretraining material | Initial sentence budget |
|---|---:|
| Basic English grammar and prepositions | 25,000 |
| Mathematical definitions and explanations | 25,000 |
| Equivalent mathematical paraphrases | 30,000 |
| Operand ordering and direction | 20,000 |
| Computational commands | 40,000 |
| Context and sequencing | 20,000 |

Aim for 5,000–10,000 verified direct templates and 30,000–50,000 supervised records from trusted data and controlled composition. These are flexible budgets. Pilot at smaller scale, expand where validation or coverage warrants it, and stop padding saturated categories. Report direct templates, normalized forms, skeletons and numerical trials separately. Do not treat numeric resampling as linguistic diversity.

## 5. Tokenizer and student architecture

Extract signed literals and bind placeholders in textual order. In “subtract 5 from 12” ARG1 is 5 and ARG2 is 12. The direction head must reverse them. For contrasting equivalent sentences maintain the same underlying variable identities when reordering mentions. Reject invalid token sequences and extra operands. Preserve negation, meaningful prepositions and unsupported operations.

Use a training-only compact vocabulary with common words, frequent subwords, individual letters and an explicit word boundary. Reserve PAD, CLS, MASK, ARG1, ARG2, RESULT and variable markers as needed. Use one deterministic tokenizer across Python, C and AVR. Include CLS in the 24-position limit per normalized clause. Never truncate silently. Log length rejections. Character fallback provides spelling coverage only. Reject unsafe interpretations even if every character is encodable.

| Property | Tiny-T24 | Tiny-T32 |
|---|---:|---:|
| Total vocabulary including special tokens | 192 | 256 |
| Model width | 24 | 32 |
| Attention heads | 2 | 2 |
| Blocks | 2 | 1 |
| Feed-forward width | 48 | 64 |
| Positions per clause | 24 | 24 |
| Deployed scalar parameters under assumptions below | 14,784 | 17,600 |

Use learned positional embeddings, bidirectional self-attention, pre-RMSNorm, residual connections and a two-layer ReLU feed-forward network. No projection biases. Use two learned RMSNorm gains per block, no final norm, CLS readout and three bias-free heads of 8, 2 and 2 logits. Parameter count is Vd + 24d + L(4d² + 2df + 2d) + 12d. Report actual exported bytes including wider gains, scales, tables, offsets and strings. An INT8 parameter count alone cannot establish fit.

- Operation head selects ADD, SUB, MUL, DIV, MOD, DOUBLE, TRIPLE or HALF.
- Direction head selects normal or reversed. Mask the direction loss where irrelevant. Keep canonical operands for commutative operations.
- Validity head selects valid or invalid. Invalid examples train validity without invented operation labels. Mask padding. Reject ties and uncertain classifications using calibration data.
- Lower double, triple and half to MUL 2, MUL 3 and DIV 2. Keep signed integer semantics. Do not encode the correct answer in input features.

Measure tokenizer coverage and length distributions first. To distinguish architecture effects from vocabulary effects, include a matched-tokenizer comparison for finalists. Start with a V1-language feasibility run and an early AVR memory sketch before expensive training.

## 6. Training sequence and controlled comparisons

**Pretrain our own student first.** Train on basic English and mathematical language using masked language modeling. Start around 15% masked content tokens, ensure a training target per example and protect structural markers. Use a training-only prediction head, optionally tied to the token embeddings. Save the pretrained checkpoint.

Then add semantic contrastive learning and expression-equivalence prediction using programmatically verified pairs. Positive pairs express the same function. Hard negatives reverse subtraction or division, change operators or add negation. Use stable A/B identities for pairs. Do not label two expressions equivalent based on a coincidental numerical result. Save separate checkpoints so the contribution of each objective is measurable.

Fine-tune on supervised operation, direction and validity labels. Mix in V1 forms, reusable input clauses and difficult negative pairs. Use early stopping on validation, class balancing where justified, gradient clipping and reproducible training logs. Compare at least three seeds for finalists. Record actual training time and reproducible commands.

**Teacher stage.** Train a task-specific 0.5–2M parameter encoder on the PC. Compare with fine-tuned BERT-Tiny if locally available or practical to obtain from a trusted public checkpoint. Record source and revision. Keep data local. Both teachers use the same semantic label order and partition rules. Require a teacher advantage on relevant validation metrics, especially direction and rejection. If neither qualifies, document why and retain supervised training.

Distill the best qualified teacher into the fine-tuned pretrained student. For each applicable head, combine ground-truth cross-entropy with temperature-scaled KL from teacher to student. Start with T=2 and equal weights, tune only on validation, and exclude unreliable teacher labels. Preserve the pre-distillation checkpoint. Remove all auxiliary, teacher and pretraining heads at export.

| Run | Purpose |
|---|---|
| T1 | Random initialization, supervised only |
| T2 | Masked pretraining then supervised fine-tuning |
| T3 | Masked, contrastive and equivalence pretraining then fine-tuning |
| T4 | Random initialization with supervised training and distillation |
| T5 | Full pretraining, supervised fine-tuning and distillation |
| T6 | Quantization-aware training of the best eligible candidate |

Run controlled ablations on the same student architecture and splits. Screen both widths, then concentrate expensive comparisons on the promising deployable architecture. Include V1 and comparable MLP/GRU baselines on the same panels. Compare the same examples before and after distillation and quantization. Select by semantic reliability, coverage, flash and cycles. Record skipped runs and reasons. Training order need not follow the run labels.

## 7. Build a real AVR transformer

Design the memory schedule before writing production kernels. Keep the first AVR milestone small enough to finish even if expanded-language generalization fails.

1. Start with INT8 weights and activations, bounded wide accumulators, explicit per-layer or per-channel scales. Derive bounds for projections, residuals, attention dots, normalization and weighted sums. Specify signed rounding, saturation, zero handling and every intermediate width. Add QAT using the actual deployment arithmetic. Investigate packed INT4 only if flash requires it.
2. Implement stable masked softmax with maximum subtraction, fixed-point scaling and flash-resident lookup tables. Use a bounded RMSNorm reciprocal square root with epsilon. Check rows of equal logits, extreme logits, padding, zero vectors and saturation. No floating point or heavyweight runtime in firmware.
3. Stream one head and query row at a time. Avoid full attention matrices. In the last block compute only the CLS query and updated CLS representation, since no later operation consumes other output rows. All input positions must still supply keys and values. Prove parity against the full final block. Never apply that shortcut to an earlier block that needs all contextual outputs.
4. At 24 × 24, one INT8 hidden matrix costs 576 B. Two cost 1,152 B before the existing 386 B static footprint. For Tiny-T24 regenerate first-block inputs from flash and token IDs while writing one output matrix, then run final CLS attention over it. For single-block Tiny-T32 stream inputs directly. Recompute K/V or use row buffers as needed. Never overwrite a still-live state. Overlay only buffers with disjoint lifetimes. Preserve the saved program and editor.
5. If neither initial model fits, train a smaller one-block 24-wide or 16-wide student with a shorter measured-safe clause limit for the bounded feasibility milestone. Keep all V1 forms expressible. Report reductions. Do not fake attention, substitute lookup predictions, or depend on a PC.
6. Implement the Python integer oracle, portable C reference and AVR-GCC firmware. Use optimized GNU AVR assembly for the core dot products and retain the assembly VM. Compare token IDs, quantized projections, attention rows, residual states and output scores against golden vectors. Require bit-exact agreement among integer paths. Report float-to-integer changes separately.
7. Run inherited host tests, simavr acceptance, diagnostic and final firmware. Add transformer-specific vectors and exercise real simulated keypad input, LCD, serial, failed replacement, D reruns, reset and long clauses. Preserve previous tests, replacing only model-specific fixtures for the V3 binary. Keep test fixtures out of final firmware.

### Target budgets

| Resource | Acceptance target |
|---|---|
| Total application flash | ≤28 KiB, including model and tokenizer |
| Static SRAM | ≤1,280 B |
| Remaining stack margin | ≥256 B untouched in worst-case simulated workloads |
| Submit to displayed result or first prompt | Typical ≤500 ms at 16 MHz, report median, p95 and maximum |

Use linker maps, avr-size, simulated cycle counts and stack high-water evidence. Include worst-case inputs and interrupts. Separate model latency from full UI latency and exclude user typing time. Identify physical bench checks as pending until actually performed.

## 8. Decide and deliver

| Level | Evidence required |
|---|---|
| 1 — Embedded feasibility | Actual self-attention drives all original semantics without a V1 fallback. All 775 host comparisons, 155 AVR sequences, UI tests and integer parity pass. Meet memory and typical latency targets. Package as experimental if Level 2 fails. |
| 2 — Candidate for replacing V1 | Level 1 plus ≥95% correct execution and ≥99% invalid rejection on the predeclared bounded held-out panel, zero silent errors across the critical suite, and demonstrably better supported-language coverage than V1. Report all silent errors. Require physical cold-start verification before recommending a live switch. |
| 3 — Broader language evidence | Report challenge-panel and combined scores against the same 95%/99%/zero-critical-error objectives. State explicitly whether the original broader objective was met. |

A failed broad-language benchmark must not cancel Level 1 engineering. If expanded inference is unreliable, isolate the bounded language, retrain and continue through simavr. If no real candidate can meet Level 1 after the smaller design, retain V1, record the measured blocker and preserve the experiment. Never reclassify failures after seeing the holdout.

Deliver V3_RESULTS.md with a short verdict, exact commands, seeds, manifests and hashes, dataset provenance, teacher and ablation results, representative failures, final weight format, build measurements, limitations and next bench steps. Save the selected student, generated headers, test vectors, toolchain versions and scripts. At Level 1 or higher, produce NeuroCPU8-V3-Transformer-experimental-lab.zip outside prior release paths with Studio project, source, portable toolchain, HEX/ELF/map files, diagnostic and final images, wiring and upload notes. Verify extraction and clean rebuild in another directory. Compare HEX hashes. Record final branch commit and recheck the original V1 hashes. Keep V1 available for rollback.

**Scope ends here.** No new hardware, UI modes, unrelated features, cloud deployment or publication. Use the existing private repository only. No automatic promotion to main.