# AetherNeuralLab — Campaign G: graph neural networks

## Scope and gate ledger

Parent commit `2b6d88af61917745c4f4a61c772c9af29000db73`; parent archive SHA-256 `088dc0f8ca80b52a850ea136e2a34601b3311bae01200457f029601bc039b33e`. Verified all 139 parent manifest entries and parent ZIP CRCs. Historical A–F archive retained byte-for-byte; historical B2 empty nested ZIP, B5 writer linkage and institutional replication remain open.

| Gate | State | Evidence |
|---|---|---|
| G1 | VERIFIED_SCOPED | GCN, GraphSAGE mean aggregation, sum MPNN and single-head GAT; graph classification, 3 seeds, 12 original and 12 corrective training runs; corrected classical comparisons |
| G2 | VERIFIED_SCOPED | Eight-class clipped root-distance classification and exact BFS connectivity/shortest-path oracle; 12 original and 12 corrective runs |
| G3 | VERIFIED_SCOPED | 1/3/6/12-layer GCN study, 9 original and 9 corrective new depth runs (3-layer G2 reused), 1-WL counterexample, permutation checks, variance and linear sensitivity probes |
| G4 | VERIFIED_SCOPED | 24-node transfer, path and dense shifts, paired edge corruption, dense/CSR CPU aggregation benchmark, 128–4096 nodes |
| G5 | VERIFIED_SCOPED | Independent numerical and graph-oracle audit, two repairs, frozen empirical graph fixtures and fresh regular-graph challenge |

New 66 neural training runs (33 initial, 33 corrective); 792 epochs (12/run). 33 distinct configurations, not 66 distinct architectures. Cumulative 385 neural networks trained, 9,902 recorded epochs, 35/60 scoped gates. No pretrained weights. No main merge or full CI. Native CPU numerical verification, not independent institutional replication.

## Design and methods

Undirected simple binary adjacency. Synthetic generator seed 5917, 320 training graphs, initially 80 each validation, test, large, path, dense and paired corrupt. Train graph size 12; large/path size 24. Graph label connected/disconnected, balanced before filtering. Node labels 0–5 exact distances, 6 reachable distance >=6, 7 unreachable. Features: constant, degree/10 and a root marker only for node tasks. Graph mean pooling. Four neural families, three seeds 17/29/43, 3 message-passing layers except depth study, AdamW lr .004, batches 32, gradient norm clip 2, 12 epochs, validation-only checkpoint selection. Graph parameter counts 1784–1946, node 1922–2096, depth study 896–7496. Not compute matched; depth and width effects confounded by parameter counts. No broad SOTA claim.

Classical baselines are logistic regression and random forest on degree statistics and triangle counts (graph) or degree, root indicator, root adjacency and root degree (node). Exact BFS independently verified against NetworkX. Classical feature budgets differ; no latency comparison to BFS was performed. BFS is exact for these tasks in O(V+E) with adjacency lists, while dense input scanning costs O(V^2). Distances are clipped labels, not exact arbitrary-distance regression. Graph classification generator couples degree/edge density to connectivity; matched regular challenge removes this shortcut.

## Repairs and invalidated results

1. Initial exact adjacency hash separation missed unrooted graph isomorphs. G5 identified 25 cross-partition witnesses: 13 train/val, 7 train/test, 4 val/test, 1 train/dense. Original training, predictions and evidence retained. WL hash only buckets candidates; exact NetworkX isomorphism resolves candidates. Filtered later noncorrupt partitions against all earlier ones, leaving 320 train, 67 validation, 69 test, 80 large, 80 path, 79 dense, 69 paired corruption. Retrained all 33 runs with unchanged configs, seeds and optimizer on the same training array and new validation set. Zero cross-partition isomorphism witnesses among noncorrupt strict splits; same-partition isomorphs retained. This is post-audit repair, not a prospectively untouched test. Test class counts 29 disconnected/40 connected; validation 27/40. Corruption derived from test, not independent, with 9 disconnected/60 connected (majority 86.96%). Path split consists of two unrooted structural types, not 80 independent structures.
2. Original `qualify.py` classical loop overwrote training variables while evaluating the logistic baseline, so random forest inadvertently fitted the final evaluation partition. Original `baselines.json` in both folders is invalid for RF claims and retained only as negative audit evidence. `baseline_repair.py` isolates immutable training variables, refits all four baselines for both datasets, saves model arrays and independently replays all probabilities by direct logistic/forest traversal. Maximum probability discrepancy 2.22e-16. Only `baselines_corrected.json` is authoritative. Original logistic results unaffected. The numerical neural replay code is unchanged by this defect.

## Corrected mean accuracies (three seeds, percentages)

| Architecture | G1 test | G1 large | G1 path | G1 dense | G2 test | G2 large | G2 path | G2 dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GCN | 87.92 | 52.08 | 50.00 | 52.74 | 64.41 | 63.14 | 37.55 | 72.40 |
| GraphSAGE | 90.82 | 50.83 | 50.00 | 53.16 | 81.16 | 77.01 | 46.46 | 91.39 |
| MPNN | 95.17 | 51.67 | 50.00 | 53.16 | 91.87 | 81.48 | 48.75 | 84.14 |
| GAT | 94.20 | 51.67 | 50.00 | 58.23 | 56.28 | 59.53 | 33.18 | 55.94 |
| Logistic | 95.65 | 62.50 | 50.00 | 64.56 | 59.66 | 57.34 | 36.93 | 74.58 |
| Random forest | 95.65 | 52.50 | 50.00 | 72.15 | 59.42 | 57.60 | 36.93 | 74.79 |

Graph classifiers collapse under size/density shifts; MPNN node classifier retains some large-graph skill but fails path extrapolation. GraphSAGE is stronger on dense node-distance shift. Corruption results require class-aware interpretation; class counts and per-class neural correct counts saved. No architecture beats exact BFS. Full seed-level results and losses in summaries and per-run histories.

## G3: proof and limitations

**Proposition (established restricted architecture limitation, not claimed novel):** For the tested graph-level models, all simple d-regular graphs of equal order and common constant/degree node features yield identical real-arithmetic graph logits, irrespective of connectivity. Proof: initial encoded state is identical at all nodes. Inductively each node receives d identical neighbor states. GCN with self loops has normalized row sum 1 on regular graphs; GraphSAGE mean equals the common state; sum MPNN sees d times that state; masked single-head attention softmax weights sum to 1 over identical states. Shared affine/ReLU transforms preserve identical states, and mean pooling returns that common state. The conclusion holds at every finite depth, for any weights. For d=2, C6 and two disjoint triangles differ in connectivity but cannot be distinguished; both have same 1-WL hash, are nonisomorphic, and all 12 corrected checkpoints agree to <=2.39e-7. This does not claim limitations of every possible GNN, positional encoding, higher-order architecture or graph algorithm.

Node-level finite receptive field: after L message-passing layers an output depends only on input features within L hops (degrees may encode one-hop boundary information), so changing a root marker outside the receptive field cannot affect that output. This supplies a restricted impossibility of exact arbitrary-length root-distance inference using a fixed number of local layers with these features. A rooted long path and a disconnected graph may have identical local neighborhoods while their true root distance differs. Global graph mean pooling not part of node model.

GCN depth means on corrected test: 1 layer 50.64%, 3 layers 64.41%, 6 layers 29.87%, 12 layers 35.27%. Relative within-graph node activation variance decreases in several deep runs but increases in others; poor optimization and smoothing are not uniquely separated. Linear random-walk diffusion sensitivity at depth 7: one far tree leaf contributes 8.138e-5, one far path node 6.859e-4; total far-tree influence 0.0104167 across 128 leaves. This exact linear operator probe illustrates dilution of individual influence; not a theorem about learned nonlinear oversquashing. All raw traces retained.

## G4: bounded sparse computation

On CPU, single-thread OpenBLAS, normalized adjacency, 24 feature columns, degree-six circulant plus self loops, identical dense and CSR matrix products, 3 warmups/15 timed repetitions. At 4096 nodes dense median 14.190776 ms, CSR 0.106969 ms (~133x), matrix storage 67,108,864 versus 245,764 bytes (~273x). Matrix representation only, excludes conversion, feature tensors and allocator peaks. This is sparse linear aggregation, not end-to-end sparse GNN/GAT training or universal speedup; size-dependent crossover in raw files. All numeric equivalence errors <1e-5.

## G5: verification

Original 800 and corrected 764 graph/root instances independently reconciled against NetworkX connectivity and shortest paths; 66/66 weights safely loaded, all finite; 594 split/model numerical replays (six local and three external per run), 594 corresponding permutation checks. Max independent NumPy/SciPy vs PyTorch logit discrepancy 7.879853842496232e-05; max permutation residual 9.1552734375e-05. Accuracy/count agreement and validation-selection checks passed. Baseline replay independent probability error <=2.22e-16. No independent execution institution.

External fixtures from installed NetworkX 3.6.1 (BSD-3-Clause package; original citations/docstrings in external_provenance.json, source fingerprints and adjacency arrays saved; package license included). Zachary karate club (34 nodes/78 edges), Davis Southern Women (32 nodes/89 edges), Florentine families (15 nodes/20 edges). Unweighted root sweep; 81 total roots, 3 graph structures; not independent sample per root and not independently downloaded from original institutions. All three are connected, unsuitable for balanced graph classification. Corrected MPNN node-distance mean accuracy 50.26%, 61.91%, 80.89% respectively. No retraining or parameter fitting on these fixtures.

Fresh challenge (separate NetworkX regular-graph generator, seed 69031): 48 graph instances at each size 12 and 24, 24 connected and 24 disconnected per size, degree exactly 3 everywhere. No isomorphism with earlier noncorrupt partitions; 19 and 48 unique unrooted structures respectively. Within-challenge repetitions quantified, no IID claim. All 12 corrected graph classifiers exactly 50% at both sizes as predicted by the proposition. All 33 frozen corrected models independently evaluated, 66 further split/model replays. No tuning. Data and oracle results preserved.

## Reproduction

Tested Python 3.13, CPU PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, NetworkX 3.6.1. Use a new working directory; do not overwrite historical archive. Run `python graphlab.py data`, then `python graphlab.py G1`, `G2`, `G3` separately. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python qualify.py` (original baseline defect intentionally reproduced; never use original RF results). Create `strict/`, copy graphlab.py and qualify.py into it byte-for-byte; run `python repair.py` from parent, then from strict/ run G1/G2/G3 and qualify.py. From parent run `python baseline_repair.py` and `python fresh_challenge.py` with thread env vars. Existing completed runs are resumed only after source, configuration, dataset and weight hashes match. Interrupted individual run restarts; not mid-epoch resume. Windows can set equivalent thread environment variables. New reproduction measurements may vary by CPU and software versions.

## Residual limitations and continuation

Local scope is bounded; no graph benchmark leaderboards, no broad natural-language/graph architecture generalization claims, no CUDA/Windows execution, no full end-to-end sparse neural kernel, no institutional replication. Historical narrow B5 and F external language gaps remain. Independent numerical implementation shares runtime dependencies and input evidence; externally authored graph fixtures are not new independent field acquisition. No novelty claims for well-known message passing and 1-WL limitations. OmO native bounded fallback; full automated Aether Synthesis vendor qualification not executed. Exact executed source committed to separate research branch; binary archive remains external. Next H1 tabular reinforcement learning, only after this checkpoint; H–L unexecuted. No merge/release authorization.
