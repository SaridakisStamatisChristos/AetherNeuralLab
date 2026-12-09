# AetherNeuralLab — Campaign J: Neural memory mechanisms

## Scope and evidence ledger

Parent I5 commit `c34afaf575282c61f65b3e13aa7c4f6a4ccca91a`; branch `research/J-neural-memory`. Parent A–I ZIP SHA-256 `98f1fdb03e6c76197929c2d093eadbd85c10c673f60b72630ede5521409813c2`, 27,546,559 bytes; 116 parent manifest entries verified. Original bytes retained without rewriting. Executed source identities verified against GitHub; source/dependency checkpoint `433973c5d2862061d94c9d7e0460ea25630134f0`. No merge or release.

| Gate | State | Scope |
|---|---|---|
| J1 | VERIFIED_SCOPED | 12 recurrent/attention models; explicit full and limited buffer plus uniform baselines; 3 seeds. |
| J2 | VERIFIED_SCOPED | 6 differentiable eight-slot models with soft circular writes and content reads, including simplified NTM-style learned erase gates. |
| J3 | VERIFIED_SCOPED | 90 conditions, 2,880 corrupted or clean cues; Hebbian Hopfield, nearest pattern, softmax-weighted pattern reconstruction. |
| J4 | VERIFIED_SCOPED | 9 shared-head continual runs, 6 post-audit task-conditioned controls; frozen capacity, interference and latency experiments. |
| J5 | VERIFIED_SCOPED | 33 primary checkpoint files, 282 numerical metric checks, 8,640 associative replays, 8,005 energy steps, 3 exact full training reproductions. |

33 primary neural runs from random initialization, 960 primary training epochs; 3 deterministic reproductions (80 epochs) separately counted. Phase A/B are sequential within one run; not separate initializations. Cumulative 637 primary neural runs (634 original initializations, three prior warm-start runs), 41,665 primary epochs, 50/60 scoped gates. No claim of institutional replication or universal architecture superiority.

## Data and method

CPU Linux, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, single thread, seeds 17/29/43. Episode has L key-value pairs, random distinct bipolar 12-bit keys and independent categorical values in [0,7]; clean query matches a stored key. Values regenerated independently each episode, so key identity alone cannot determine label. Query not supplied to write controller. Repeated-key challenge has conflicting values and target from latest write; near challenge inserts one-bit distractor; noisy query adds Gaussian noise SD .65. Primary training length 8, 640 train, 160 validation, seven 320-example test partitions. 3,040 episodes, disjoint at full ordered key/value/query bytes; key identities can recur and intentional pair structure can recur. Independent fresh generator adds 256 episodes at length 24, no overlap with prior exact episode bytes; not an independently acquired empirical dataset. All data hashes recorded; synthetic data only. Training uses train data for updates, validation NLL for selection; no held-out fitting. No pretrained weights. Six families, 20 epochs, batch 32, Adam .003, clip 2.0. Parameter counts differ, not compute matched. All measured curves and best weights retained, not every intermediate optimizer state. Per-run completion atomic; incomplete run restarts; resume validates source, data and weight hashes for main experiments. Controls check source/data/weight hashes and method/seed in stored configs on qualification; no optimizer continuation. Data generation uses deterministic NPZ data and fixed seeds. J4 primary continual runs were executed before the independent J3 batch; no data or model dependency between them. Post-audit controls are explicitly diagnostic, not prospective unseen-test claims.

## J1/J2 — Capacity and retrieval

Mean accuracy (%) across three seeds:

| Family | Parameters | 8 | 16 | 32 | 64 | Repeat | Near | Noise | Fresh24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 2192 | 13.96 | 11.98 | 11.98 | 12.92 | 11.25 | 13.12 | 13.54 | 10.68 |
| GRU | 4400 | 18.54 | 15.21 | 14.27 | 13.02 | 18.65 | 18.33 | 19.27 | 16.67 |
| LSTM | 5504 | 22.40 | 18.85 | 15.83 | 11.35 | 18.96 | 20.94 | 22.29 | 17.84 |
| Attention | 681 | 100 | 100 | 100 | 100 | 50.94 | 99.90 | 99.38 | 100 |
| Bank | 683 | 100 | 54.79 | 32.29 | 19.69 | 99.90 | 99.48 | 99.38 | 42.84 |
| NTM-style | 1691 | 100 | 56.98 | 31.56 | 19.06 | 99.48 | 99.58 | 99.48 | 41.28 |
| Full buffer | 0 | 100 | 100 | 100 | 100 | 100 | 100 | 99.38 | n/a |
| Last 8 buffer | 0 | 100 | 54.38 | 31.56 | 20.00 | 100 | 100 | 99.38 | n/a |

Uniform chance 12.5%. The attention model applies shared linear key/query projections, learned temperature and value projection, and a softmax-weighted read; it is not a full language-model Transformer. It retains all projected keys/values. Eight-slot models use a known cyclic location schedule, learned shift and temperature, not fully learned NTM addressing; NTM-style adds learned featurewise erase gates. They have near-perfect repeat accuracy on the particular challenge where the conflicting write is last and occurs within eight slots; this does not prove arbitrary overwrite semantics. Overcapacity results track the last-eight baseline, not a proof of information-theoretic capacity. Mean inference latency in ms (batch 32, three seed medians, nine repeats, three warmups): attention .0803/.1706 at 8/64; bank .5191/3.1103; NTM-style .8222/5.5574; RNN .1501/.6587; GRU .2864/1.5668; LSTM .2119/.6580. Host-specific, single thread, not end-to-end streamed inference. Logical retained state per example: attention 48L floats; bank/NTM 384 floats; RNN/GRU 24, LSTM 48. Implementation actually materializes projected sequence arrays and input tensors; logical retained state is NOT measured peak memory. No asymptotic whole-system memory claim. Full explicit buffer exact lookup is the credible algorithmic baseline and requires storing the relevant pairs.

### Established mathematical limitation (restricted architecture)

Let f(q, [(k_i,v_i)]) = W_o sum_i softmax_i(s(q,k_i)) W_v(v_i)+b, with s and W_v independent of position/order. Permuting pairs permutes scores and values together, so the sum and logits are invariant. Consider two sequences differing only by exchange of distinct values at two occurrences of the same query key, leaving all other pairs fixed. They are permutations of the same pairs. Latest-write targets differ. Any deterministic classifier using these identical logits can be correct on at most one member of each balanced pair; average accuracy <= 1/2. For randomized prediction with identical distributions, the same bound holds in expectation. Independent float64 evaluation of 320 pairs per attention checkpoint gives paired accuracies .4984375, .5, .5 and maximum logit difference 8.88e-16. Original unpaired repeat accuracy 50.94% is consistent with the distinction. This is a proved restricted invariance limitation, not a new novelty claim or a limitation of all attention architectures. Adding order information, versioned lookup, or explicit writes is an avenue for K, with a direct order-aware non-neural baseline required.

## J3 — Associative memory

64-bit bipolar patterns; loads 4,8,16,32,64; independent random patterns or correlated patterns (common base, 15% flips), cue corruption 0,10,25%; 3 seeds, 32 cues per condition. Hebbian symmetric zero-diagonal matrix, asynchronous fixed-per-seed permutation, retain bit on zero field, max eight sweeps; exact pattern and bit accuracy retained, all cue/pattern arrays and outputs preserved. Explicit nearest and one-step softmax-weighted reconstruction (not trained modern Hopfield or full iterative dynamics) compared. At 10% corruption independent Hebbian exact recall at increasing loads 100%, 78.125%, 31.25%, 0%, 0%; nearest 100% in all five observed conditions. At correlated 64-pattern/25% corruption, Hebbian 0%, nearest 72.92%, softmax 26.04%. Multiple cues share pattern sets; not IID structural replications. No universal capacity claim.

Energy proof: for symmetric W with zero diagonal and E(x)=-x^T W x/2, changing only coordinate i from x_i to x'_i changes E by -(x'_i-x_i) sum_j W_ij x_j. Choosing sign of local field (or retaining at zero) makes this nonpositive. This proves monotonic energy for the specified asynchronous update, not recovery of the original pattern or finite convergence in eight sweeps. Independent integer calculation (W numerator = P^T P) reproduces all 8,005 sweep energy transitions with zero discrepancy and all 2,880 Hebbian outputs. All 8,640 method/cue outputs rechecked.

## J4 — Continual learning and task identity

Two binary linear rules on same eight-dimensional input distribution: A = x0+.5*x1 > 0, B = x2-.5*x3 > 0. Shared-head primary models do not receive task ID; input/labels overlap intentionally between tasks, partitions independent. 512 train/192 validation/384 test examples. 20 epochs per phase, 64-item replay buffer or EWC-like diagonal empirical Fisher penalty (lambda 20); phase A validation winner initializes B, optimizer reset, phase B selects by mean A/B validation NLL. Selection uses old-task validation availability. EWC computes Fisher on 128 train examples. Replay extra forward cost not matched. All methods use the same phase A weights for a seed. Results averaged over 3 seeds:

| Method | A before B | A after B | B after B | A loss in points |
|---|---:|---:|---:|---:|
| Naive shared head | 99.22% | 66.93% | 78.73% | 32.29 |
| Replay shared head | 99.22% | 69.97% | 75.52% | 29.25 |
| EWC shared head | 99.22% | 67.45% | 78.21% | 31.77 |
| Naive conditioned | 98.87% | 66.23% | 79.95% | 32.64 |
| Replay conditioned | 98.87% | 74.13% | 86.63% | 24.74 |

With no task ID and uniform task weighting, a single prediction can satisfy both labels when equal, only one when unequal. Therefore average accuracy <= (1+fraction of agreeing labels)/2 = 73.177% on this paired test set. Shared-head results conflate forgetting with unavoidable conflict. Post-audit controls add one task-indicator coordinate, train independently, retain same splits and seeds; replay improves retention and new-task performance in this limited setup. Controls motivated by logical audit and evaluated on already examined task distribution; not pristine prospective benchmark. Retention still imperfect. No universal continual-learning claim.

## J5 — Qualification and reproduction

- 27 primary original runs replayed by separately coded NumPy/SciPy forward equations, 234 metric comparisons (including 18 fresh24 comparisons); 6 conditioned controls add 48 metric checks, finite weights, parameter, hash and validation selection audits. 33 files contain 48 phase/model states (18 retrieval + 30 continual snapshots).
- 3,040 original episodes exact oracle checks, all continual labels rederived, all 12 data hashes checked, exact episode/split disjointness. Independent fresh24 generator and frozen replay on all 18 retrieval models.
- Max primary logit discrepancy 1.3867553423363432e-05; max primary NLL discrepancy 1.7818190230500797e-06; controls max NLL discrepancy 3.2661996218763534e-07. Predicted class agreement required for retrieval. Recurrent, attention and memory bank equations reimplemented separately; same host/dependencies, not independent institution.
- Full selected retraining J1_attention_17, J2_ntm_17, J4_replay_17: byte-identical weight files, identical histories and metrics, 80 additional epochs (excluded from primary totals). No cross-platform determinism claimed.
- Historical A–I bytes preserved. Historical B2 archive defect, B5 writer linkage and natural-language external neural validation remain open. No external empirical memory dataset, Windows/CUDA qualification, full automated vendor-stack qualification or institutional replication. Algorithms not parameter/compute matched; miniature scope only. No claim of novelty.

Reproduce in fresh directory with exact dependencies (Linux CPU): export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; python memorylab.py data; python memorylab.py J1; python memorylab.py J2; python associative.py; python memorylab.py J4; python audit.py; python controls.py; python control_audit.py. Scripts operate in their containing directory, data and results retained, complete main runs skip if identities match. Reproduction copies data/code to separate directory. Do not execute historical archives blindly. Next K1: evidence-driven original architecture hypothesis generation, targeted prior art, prespecified falsifiers; no main merge or release.
