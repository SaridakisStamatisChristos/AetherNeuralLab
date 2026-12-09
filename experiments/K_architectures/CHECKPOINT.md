# Campaign K — scientific qualification and continuation

Parent J5: fe7cac4b4bec1ecba747539115b047607a308145.
Parent A–J archive SHA-256: 37612d3a04070ae2e82f10ad0255a27cda1035a70ff0a316ee9dea78e7b7b72f.
Verified executed source/dependency commit: 5ad9625d450fd73d91bd3acc0f0db417eb93d635.

## Scientific status
K1–K5 VERIFIED_SCOPED for executed local experiments and documented falsification. Novelty UNVERIFIED. All 3 prespecified hypotheses FAILED. No SOTA or publication-ready novelty claim. 40 primary runs, 720 epochs, 8,640 updates, 552,960 training example presentations, 682 nominal parameters, eight architectures x five paired seeds. Four deterministic full reproductions (72 epochs) counted separately. Cumulative 677 primary neural training runs, 674 random initialization runs, three previous warm starts, 42,385 primary epochs, 55/60 scoped gates.

Candidate: suffix-maximum veto (SMV). With learned match gate g_i, raw weight a_i = g_i*(1-max_{j>i}g_j)^p, normalized; tested p=1,2. Closest literature: stick-breaking attention (Tan et al., ICLR 2025), ALiBi (Press et al., ICLR 2022), delta-rule fast weights (Schlag et al., ICML 2021), Gated DeltaNet (ICLR 2025) and Gated DeltaNet-2 (2026). Max vs product is established fuzzy aggregation algebra (maximum vs probabilistic-sum t-conorm). Search based on retrieved bibliographic records/abstracts, not an exhaustive independent prior-art assessment. No exact equivalence to complete SMV variant established by retrieved records; that does not prove novelty. Protocol frozen locally before training, not independently timestamped public preregistration.

| Variant | 12-entry conflict | 128-entry conflict | Weak128 | Fresh96 |
|---|---:|---:|---:|---:|
| Content | 37.60% | 37.71% | 41.09% | 50.83% |
| Linear recency | 94.32% | 32.34% | 32.66% | 14.32% |
| Stick normalized | 94.69% | 85.52% | 74.06% | 74.74% |
| Stick raw | 94.69% | 85.52% | 74.06% | 74.74% |
| Gate only | 36.61% | 37.24% | 35.52% | 44.69% |
| SMV p=1 | 94.53% | 85.57% | 76.82% | 85.52% |
| SMV p=2 | 92.97% | 80.10% | 62.81% | 82.97% |
| Simplified delta | 83.59% | 32.76% | 26.56% | 44.69% |
| Exact raw latest-match | 100% | 100% | 100% | 100% |

Prespecified H1, H2, H3 candidate-control differences -5.4167, -11.25, -14.0104 percentage points, respectively. All failed. Additional frozen Fresh96 challenge: p=1 vs normalized stick +10.78125 pp, positive all five paired seeds, descriptive bootstrap [8.8542, 12.7604] pp. Not confirmatory; no tuning. Further paired multiplicity stress with 256 random-valued distractors: p=1 80.86% vs stick 66.25%; coherent wrong values p=1 49.77% vs stick 45.16%. No general robustness claim.

Restricted mathematical proofs (not new general theorems): (1) binary gates with at least one match give exact latest-match read; 16,356 exhaustive cases up to length 12. (2) appending gates <= existing suffix maximum leaves raw weight unchanged; p=1 raw weight >= stick raw weight, not normalized dominance. (3) true gate .9 and n false gates .1: p=2 normalized true mass .729/(.729+.081(n-1)+.1), tends to zero; coherent incorrect values can overwhelm retrieval. No formal proof assistant run. No constant-memory unknown-future-query guarantee.

## Verification
40 finite checkpoints, 360 independent NumPy/SciPy vs PyTorch model-split comparisons, 130,560 individual predictions, zero prediction disagreements, max logit error 1.9344143040611605e-05, max NLL error 1.402424644414424e-06. 3,648 exact-input-disjoint primary episodes and 384 independently generated fresh episodes audited. 400 additional NumPy-only frozen stress model-condition evaluations. Four selected full same-host training reproductions byte-identical weights and training histories. Historical recursive inventory matched 1,593 recognized top-level string-to-SHA manifest entries; original known zero-byte B2 nested ZIP anomaly retained, not repaired. Same execution host and conceptual task; not independent institution or evidence of provider independence.

## Artifact identity
AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip: 29,940,553 bytes.
SHA-256: 5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d.
121/121 new archive manifest entries verified, manifest SHA-256 e3d93116a1a57e2794fdfcc2a6a055fb90fa33a93ac4263d8d737d215a07fbae.
Parent A–J ZIP retained byte-for-byte, 125/125 parent manifest entries verified.
External downloadable archive; binary archive not uploaded to GitHub.
REPORT.md SHA-256 050314beefe2b62db3bc9a740e68e2f6585b859d4dc72a86317aa0e4ab0add46.
EVIDENCE_LEDGER.json SHA-256 b733a663ce5671ad200201ecc26bc518654f59edcf57d7500c08e7b1d71140b1.
K5_audit.json SHA-256 7555b17879776d288be51286795aa1fce18e33c87899e0f6d330af72c23918ec.
K5_reproduction.json SHA-256 78a98c9447c277e50a3ac74a328c594660f78d97c479921be217c3668838b957.
K4_stress.json SHA-256 4c2574a9a0611b4b2bc2b244f77f5bbaf2b57de525866a0297f3cdca78d5d1c2.
PROTOCOL.md SHA-256 cefc2040a4408ff79e9170406f9dc1e518d08a393b6c030c43d1b3b0da284568.

Verified exact Git blobs:
- k.py 8a2470cfee23cd658bd3c4b5505baa3e2e230f37
- audit.py c08bab880b0279fc6b97def737f5ff106ead1042
- reproduce.py 2ac54daf858ced0079850ca3635800f37984f873
- stress.py 8b61379805f24d2e0a1468c15635b1b8c231333e
- PROTOCOL.md 1ebf7002f77cdb375183254e35584ed408445fec
- requirements.txt 7598b1d97a105225bc0f2af1fcff73c52ae0e01b

## Reproduction
Linux CPU Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. In a fresh directory run python k.py data, python k.py train, python audit.py, python reproduce.py, python stress.py. Completed training skips only on matching source/config/train-val data/weights hashes; incomplete runs restart, not optimizer continuation. Raw datasets, all weights and histories, theorem and novelty ledgers, failure results, audit logs, reproduction artifacts in cumulative archive.

## Scope and next
K locally qualified; novelty, independent institutional replication, empirical external datasets, full canonical baseline reproduction, wall-clock/FLOP matching, native Windows/CUDA validation, full automated vendor/identity-safe qualification remain open. No main merge, expensive CI or release. Historical B2, B5 writer linkage and F external natural-language gaps remain. Next L1–L5 final qualification, independent selected reproductions, consolidated atlas/manuscript/theorem ledger/negative results/reproduction manual and final evidence-closed archive. No automatic release or merge.
