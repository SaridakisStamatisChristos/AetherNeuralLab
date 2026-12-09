# AetherNeuralLab Campaign F — miniature language models

## Scope and evidence ledger

Parent commit `e065ea7ab930baef964ca8481e5e8c89af04f2ac`; branch `research/F-miniature-language-models`. A–E preserved byte-for-byte, parent archive SHA-256 `18084bce7b5a4a1db7a8f0dc57e7877ffb41bd125eb391d810b2c865ed7ff28d`.

| Gate | State | Actual scope |
|---|---|---|
| F1 | VERIFIED_SCOPED | 1,200 distinct grammar documents, five natural-language public-domain literary extracts, 4 tokenizers, 4 n-gram orders, 32 corpus/tokenizer/partition records. |
| F2 | VERIFIED_SCOPED | 15 randomly initialized synthetic-grammar models, five architecture families, three seeds, validation-only checkpoint selection. |
| F3 | VERIFIED_SCOPED | 30 scaling runs, ten settings × three seeds; reported normalized bits/byte and CPU timing. |
| F4 | VERIFIED_SCOPED | 6,480 strict EOS prompted generations and 720 unconditional generations; exact arithmetic and echo oracles, shift and long tests. |
| F5 | VERIFIED_SCOPED | 45 independent NumPy/SciPy checkpoint replays, 180 split replays, 45 fresh-grammar evaluations, 128 independent n-gram checks; independent acquired literary excerpt for tokenizer pilot only. |

New 45 models, 348 recorded epochs; cumulative 319 models, 9,110 epochs, 30/60 gates qualified within documented local scopes. Counts A–E originate from prior ledger, corroborated by 274 finite weight files, not a retraining. No institutional replication or broad natural-language neural model qualification.

## Historical integrity

15 readable nested ZIPs (including outer archive), all CRCs passed; 921 manifest entries checked, 274/274 historical weight files loaded with `weights_only=True` and finite tensors, 19/19 historical Python files parsed, 276 JSON entries parsed. One zero-byte B2 self-named nested ZIP is invalid; preserved unchanged. No historical training repeated. B5 writer linkage and institutional replication remain open.

## F1 corpus and tokenization

Grammar generator seed 9271: 720 train, 120 validation, 120 test, 120 long, 120 shifted documents. Pair-group partition `(a+3b) mod 5`: train 0–2, validation 3, test/long/shift 4. All documents unique across splits; atom-level overlap intentionally allowed. Grammar is digit addition modulo ten and first-symbol recall. Long payload length 8–12 vs train 2–5; shift introduces z, unseen in train. Literary train=3, validation=1, test=1 short samples, no neural training on them. Original authors public domain, local ConTeXt transcription GPL package notice and license included; not representative of contemporary natural language. Source hashes preserved.

| Tokenizer (grammar test) | Vocabulary | Tokens/doc | UNK | Roundtrips | Fixed payload bits/byte |
|---|---:|---:|---:|---:|---:|
| char | 21 | 17.425 | 0 | 120/120 | 5.000 |
| byte | 259 | 17.425 | 0 | 120/120 | 9.000 |
| word | 411 | 15.000 | 33 | 87/120 | 7.747 |
| bpe | 323 | 6.267 | 0 | 120/120 | 3.237 |

Word tokenization includes whitespace and punctuation and is lossy on unseen words, so its smaller apparent payload is not lossless compression. BPE payload excludes model/merge table/framing overhead; no overall compression claim. N-grams use add-0.1 smoothing, BOS histories and EOS targets, with no fitting on held-out data. Comparisons across tokenizations use loss per original UTF-8 byte including EOS, suppressed if any UNK occurs.

## F2 model comparisons

| Family | Parameters | Test NLL mean | Seed SD | Test bits/byte | Long NLL | Train seconds mean |
|---|---:|---:|---:|---:|---:|---:|
| mlp | 10901 | 0.799104 | 0.016495 | 1.219024 | 2.291996 | 0.493 |
| rnn | 11029 | 0.809067 | 0.000942 | 1.234224 | 1.354570 | 0.514 |
| gru | 9525 | 0.814540 | 0.006380 | 1.242572 | 1.534649 | 0.827 |
| lstm | 9813 | 0.816961 | 0.004958 | 1.246266 | 1.594557 | 0.485 |
| transformer | 10741 | 0.744612 | 0.020795 | 1.135897 | 2.877605 | 0.978 |

Seeds 17/29/43, AdamW lr .004, 8 epochs, batch size 32, 24-token nonoverlapping document chunks, gradient clip 1, deterministic CPU. Padding excluded from loss, no cross-document context. Parameter budget 9,525–11,029, not exact FLOP parity. Recurrent hidden state resets at chunk boundaries. Test metrics evaluated on frozen best validation epoch. Transformers use learned positions. Timing is local, not universal hardware performance.

## F3 scaling and efficiency

| Transformer variant | Parameters | Test bits/byte | Long bits/byte | Training targets/run |
|---|---:|---:|---:|---:|
| bpe | 30371 | 1.32978 | 2.58238 | 41448 |
| byte | 26211 | 1.15616 | 4.70723 | 106784 |
| ctx40 | 11253 | 1.13404 | 4.12563 | 106784 |
| ctx8 | 10229 | 1.29841 | 2.72545 | 106784 |
| data180 | 10741 | 1.39274 | 3.62295 | 26744 |
| data360 | 10741 | 1.19658 | 4.04589 | 53488 |
| depth2 | 19285 | 1.15792 | 4.25222 | 106784 |
| steps4 | 10741 | 1.18556 | 4.00794 | 53392 |
| width16 | 3333 | 1.21421 | 4.00471 | 106784 |
| width48 | 22245 | 1.13679 | 4.51908 | 106784 |

Base 32-wide, one layer: 1.13590 test bits/byte. Increasing docs 180→360→720 reduced test loss; 48 width and 2 layers did not improve consistently. BPE 1.3298 vs char 1.1359 bits/byte under equal document exposure, not equal training tokens or compute. Scaling is a one-factor mini-regime study, not a fitted general scaling law. Tokenizer in reduced-data experiments fitted on full training partition (fixed char vocabulary, no held-out contamination); comparisons do not represent fully data-budget-matched tokenizer learning. F3_inference.json preserves ten timed forwards after three warmups, with tensor shapes; batch sizes/lengths and token semantics vary.

## F4 strict generation and reasoning

| Model | Test syntax | Test arithmetic | Test echo | Test exact | Long exact | Shift exact |
|---|---:|---:|---:|---:|---:|---:|
| F2_mlp | 100.00% | 6.39% | 70.28% | 3.89% | 0.83% | 3.61% |
| F2_rnn | 100.00% | 9.17% | 20.83% | 0.00% | 2.50% | 1.11% |
| F2_gru | 100.00% | 10.00% | 31.67% | 4.17% | 3.61% | 3.89% |
| F2_lstm | 100.00% | 5.83% | 34.44% | 1.67% | 0.83% | 3.06% |
| F2_transformer | 100.00% | 9.17% | 100.00% | 9.17% | 0.00% | 10.00% |
| F3_byte | 100.00% | 10.83% | 97.50% | 10.83% | 0.00% | 8.61% |

Exact arithmetic oracle `(a+b)%10` and exact echo `seq[0]`; both correct by construction in all 1,200 source documents. Test arithmetic uniform-guess baseline 10%; training-majority digit 9 gives 9/120=7.5% test. Transformer 9.17% arithmetic is near chance, despite perfect short echo. Short test learned syntax is not learned addition. Long failure is confounded by context truncation/repositioning, chunk reset, longer grammar payload and learned absolute positions; it does not isolate a universal architectural incapacity. Shift on char models has an unknown input symbol; suffix-only scoring preserves original prompt, not full-input reconstruction. Byte shift control tested. 31/720 unconditional generated samples satisfy syntax+arithmetic+echo and EOS; 1 exact train duplicate, 719 EOS stops. Exact duplication does not prove or disprove memorization beyond this corpus.

Adversarial repair: original scorer stripped special tokens and did not require EOS; original source and outputs preserved under pre_repair. Repaired scorer rejects generated BOS/UNK and requires EOS, evaluates suffix against original prompt, and adds byte-model shift controls. No retraining.

## F5 independent qualification

45/45 checkpoints loaded; 180 split replays, 45 fresh corpus replays. Maximum absolute logit discrepancy 9.866122445e-06; max mean NLL discrepancy 2.646281603e-07; 45 causal future-mutation tests max error 0.0. Independent NumPy/SciPy double-precision forward, including MLP, RNN/GRU/LSTM and explicit pre-norm Transformer; independently rebuilt target windows, counted tensors and checked validation-only selection. 238 newly enumerated unique documents from a separately coded same-grammar generator, disjoint from all existing partitions. This is implementation-level/data-generator independence, not external task or institutional independence.
128 n-gram likelihood comparisons (maximum discrepancy 3.250733016e-13); independent BPE merge checks, token roundtrip, train vocab, partition checks. External acquired public-domain Shakespeare excerpt (421 bytes), source GitHub karpathy/char-rnn full blob 7dcb3a2d4cc3b48b6283dd46870bfeb78f88aac9 lines 1–25, excerpt hash 7e86fc1d118ab3749bdf90d3973f97a4a394efeb5c248cc1adfdafb4934c5f33; char 15 UNK and word 70 UNK, byte/BPE zero UNK and exact roundtrip. Independent provider acquisition for tokenizer/n-gram pilot only; no external natural-language neural model validation.

## Outstanding scientific limitations

- No independent institutional replication, cross-dataset writer identity for B5, large representative natural-language corpus, real-language neural training/generalization, or external provider replication of synthetic grammar. Direct network Git clone unavailable; GitHub connector acquisition used for a short public literary excerpt, no expensive CI.
- Same train corpus and small seed count; no architecture universality, causal mechanistic proof, general scaling law, or novelty claim.
- F2 parameter matched approximately, F3 equal document exposure but not compute/parameter matched across tokenizers, context truncation confounds extrapolation.
- Atomic per-run final checkpoints only; interrupted incomplete run restarts, finished verified runs skipped; original per-epoch histories preserved, optimizer states not saved.
- Framework skills applied as ChatGPT-native procedures; OmO local RPC unavailable, no spawned independent agents or institutional assurance. Aether Synthesis identity-safe distinction maintained; no automated full vendor audit stack executed.

## Reproduction

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, x86_64, CPU single thread.

Extract archive, retain original A–E ZIP bytes. From F/ use `python f1.py`, `python f2.py F2`, `python f2.py F3`, `python f4.py`, `python f5.py`, `python f5_token_audit.py`. Historical integrity: `python audit_history.py ../AetherNeuralLab_Campaigns_ABCDE_ExternalQualified.zip history_audit.json`. For exact historical artifact integrity, verify manifest before reruns; timing JSON is not bitwise reproducible and fresh output directory recommended. GitHub committed source scripts plus excerpt; archived source samples required for offline F1.

## Next dependency-ready work

Campaign G1 graph neural architectures. Begin only from verified F checkpoint and cumulative archive. Follow master continuation specification, retain prior D–L roadmap; no main merge or final release.
