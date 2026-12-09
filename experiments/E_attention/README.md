# Campaign E — attention, positional information and retrieval

Parent: efc8a31404b10e344fe40197d92d2c5dac0bd1aa. Parent A–D archive SHA-256 verified: 547abffc1db736ceec6a20abf5c1e464eed1c96b5530ca96bfdab3417284f039; 227 manifest entries and ZIP CRC checked. No prior training repeated.

| Gate | State | Evidence |
|---|---|---|
| E1 | VERIFIED_LOCAL | 9 models, 3 seeds, closely matched parameter budgets on historical digits split |
| E2 | VERIFIED_LOCAL | 12 models, sinusoidal, learned (clamped beyond length 16), clipped relative, and no-position ablations; 32/64/96 length extrapolation |
| E3 | VERIFIED_LOCAL | 6 models, causal vs deliberately leaky bidirectional next-token prediction, future intervention and padding tests |
| E4 | VERIFIED_LOCAL | 9 models, exact, bounded radius-2 local and ELU-feature linear attention, matched parameters; CPU timings and principal intermediate sizes |
| E5 | PARTIAL | 36 independent NumPy checkpoint replays, 72 extra replays, 20 scalar attention cases, 20 padding cases, 6 future interventions, 3 permutation tests, 4 split checks; independent acquisition unavailable |

36 new neural networks, 528 epochs; cumulative 274 networks and 8762 epochs. Seeds 17/29/43, minimum validation cross-entropy selection, train/validation/test separation. Synthetic tasks use independent PRNG seeds and exact duplicate input checks at trained lengths. Historical writer-disjoint digit sample replayed (same acquisition source). MNIST download failed due to DNS. No independent provider attestation, no Windows or CUDA qualification. All results, including inferior configurations, are retained.

E1 held-out accuracy: MLP 96.30%, attention 93.52%, GRU 93.06%. E2 sinusoidal 95.31% at length 16, 54.82% at 96; relative 81.90% and 60.68%; no-position near chance. E3 causal mode accuracy 84.77%, bidirectional 100% (invalid autoregressive comparison because future inputs contain target). Future perturbation changes causal earlier logits exactly zero in all three tests. E4 exact and linear 100% at length 24, 86.07% and 59.38% at length 96; local near chance. Single-layer radius-2 receptive field cannot access distant marks. Explicit dense attention 208.626 ms, local 8.384 ms, linear 5.066 ms at length 512 and batch 16 on one CPU thread; no optimized fused baseline, no peak memory measurement. Principal intermediate sizes are analytical counts, not RSS. Linear feature-map attention is a different kernel, not an exact softmax approximation guarantee. Causal linear and relative local kernels explicitly unsupported. Padded query output is not asserted zero; valid query outputs invariant to padded key/value modification.

Max checkpoint loss replay discrepancy 4.6078500237634046e-7; independent scalar attention discrepancy 8.881784197001252e-16. Numerical oracle uses NumPy float64 and SciPy, shares the original dataset generators, and does not retrain. Exact algorithmic labels independently checked on order/retrieval tasks. No novelty or universal performance claims.

## Archive
AetherNeuralLab_Campaigns_ABCDE.zip, 12,345,731 bytes, SHA-256 48458f06bb1f6f4bf6fa588c3324af43f1d0ce2cde772c1b63f28ceb2f1d38a9. 103 manifest entries verified; original ABCD ZIP preserved byte-for-byte. Summary JSON SHA-256 c8c26c6560fbfa9991b506039b756f4a64814d20b7fa30f2328ecb81cdac6bfd. Archive delivered externally, not hosted in this repo. Weights, histories, source, split, sample, benchmark, audit and negative results included.

Exact executed Git blobs verified by readback: run.py f5fb6c84666b79865f03b337041fae1a81bb29b7; audit.py 7678407cdfeafc22dd7cc4fcb6c19c054f632500; benchmark.py 490f5d9b76060c724382235ed2e0c196594d58cd.

## Reproduction
From extracted E directory, install CPU PyTorch, NumPy, SciPy, scikit-learn and threadpoolctl (versions in environment.json). Run python run.py E1 (repeat E2/E3/E4), optionally partition by worker arguments i n. Completed runs checked by digest and skipped. python audit.py replays stored checkpoints and tests arithmetic; python benchmark.py measures timings. Original split and external sample included in archive. Use a separate directory for fresh training. The executed source files are committed to research/E-attention with exact Git object identities verified. No merge to main.

Next: Campaign F1, miniature language model corpus and tokenization. C5/D5/E5 external acquisition gates remain open.

## L0 correction: E3 interpretation
Causal seed 17/29/43 mode accuracies are 54.296875%, 100%, 100%; bidirectional 100% for all three. The mean gap is entirely driven by a single causal seed failure. It does not estimate the performance effect of future-token leakage. Separate future-token interventions show exactly zero causal earlier-logit change in all seeds, and nonzero bidirectional changes. Bidirectional remains invalid as an autoregressive baseline. See [review response](../../docs/REVIEW_RESPONSE.md).

Historical split.json now tracked byte-for-byte (05a1e107a121eefa09a4e203a279fe291374a35e); E1 digits() loaded 1077/360/360 examples in L0 without retraining.
