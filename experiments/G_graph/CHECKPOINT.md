# Campaign G — verified continuation

Parent F commit: 2b6d88af61917745c4f4a61c772c9af29000db73.
Parent archive SHA-256: 088dc0f8ca80b52a850ea136e2a34601b3311bae01200457f029601bc039b33e.
Exact executed source commit: d2fdc6ee68600605a1e900e00cb3c329832df871.

## Gate status
G1–G5 VERIFIED_SCOPED. 66 training runs (33 original + 33 corrective), 792 epochs, 385 cumulative runs, 9902 cumulative epochs, 35/60 scoped gates. No pretrained weights, institutional replication, full CI, main merge or release.

| Model | G1 strict test | G1 24-node | G1 path | G2 strict test | G2 24-node | G2 path |
|---|---:|---:|---:|---:|---:|---:|
| GCN | 87.92% | 52.08% | 50% | 64.41% | 63.14% | 37.55% |
| GraphSAGE | 90.82% | 50.83% | 50% | 81.16% | 77.01% | 46.46% |
| MPNN | 95.17% | 51.67% | 50% | 91.87% | 81.48% | 48.75% |
| GAT | 94.20% | 51.67% | 50% | 56.28% | 59.53% | 33.18% |
| Logistic | 95.65% | 62.50% | 50% | 59.66% | 57.34% | 36.93% |
| Random forest | 95.65% | 52.50% | 50% | 59.42% | 57.60% | 36.93% |

Two corrected defects: exact adjacency hashes missed 25 cross-partition isomorphism witnesses; filter and retrain all 33 configurations, zero strict witnesses. Original RF fit used overwritten last evaluation arrays; invalidated, corrected and independently replayed train-only baselines, probability discrepancy <=2.22e-16. Retain all original results. Strict test 69 graphs, validation 67; class imbalance and post-audit filtering disclosed. Path cases only two unrooted types. Corruption paired, not independent.

66 weights finite. Original 800 and corrected 764 graph/root instances reconciled with NetworkX. 594 split/model NumPy/SciPy numerical replays, max logit error 7.879853842496232e-05, max permutation error 9.1552734375e-05; 594 permutation tests. External NetworkX karate, Davis, Florentine graph fixtures (81 roots total), not independent institutional replication. MPNN node means 50.26%, 61.91%, 80.89%.
Fresh degree-matched regular graph challenge: 48 instances at each size 12, 24, balanced connectivity, 3-regular, zero isomorphism to earlier noncorrupt partitions; 19 and 48 unrooted structural types. All 12 frozen graph classifiers exactly 50% at both sizes. All 33 strict models evaluated; 66 further replay checks. No fitting.
Proof: for equal-order regular graphs with constant/degree features, all node states equal by induction under tested mean/sum/GCN/attention aggregators. Mean pooling therefore cannot distinguish connectivity. C6 vs two triangles is a counterexample; 12 checkpoint logit differences <=2.39e-7. Established restricted architecture limitation, no novelty claim.
Sparse linear aggregation at 4096 nodes: 14.190776 ms dense, 0.106969 ms CSR, matrix storage 67108864 vs 245764 bytes. Not end-to-end sparse GNN speedup.
Depth study 1/3/6/12-layer GCN means 50.64/64.41/29.87/35.27%, relative node variance not uniformly decreasing. Linear sensitivity probe only.

## Artifact identity
Cumulative AetherNeuralLab_Campaigns_ABCDEFG.zip: 19338855 bytes, SHA-256 fb5bf5eae0dd995f47a7a3d7b76a9f1962bd94c1a18421db3f2253d07b709df7. 204 manifest entries verified; manifest SHA-256 9dba08442d9da303dba0d55b4bdaf1e458415488f47eedc298a6bc096d11d237. Parent ZIP byte-for-byte unchanged, all 139 parent manifest entries verified. External downloadable binary archive, not uploaded to GitHub.
Full local REPORT.md SHA-256 184dd683f70238e0ee720b6aab57065369dfeb1e1d13c60f5afb1e8ad61319c4.
Full EVIDENCE_LEDGER.json SHA-256 43b5b10ece853fdda001d24bd264776682cacb0dfae4eabd442a02b22a2792ed.
Exact executed Git source blobs checked:
- graphlab.py 02a92d29a414a1b10a3e6ccb984bffea7224a85b
- qualify.py 77d5c63e43d5cab46c667abb5630254c22fcc584
- repair.py 0be679b9e612a915801f27b50614fbc36f5ee736
- baseline_repair.py 7f6e47d482ddb4bbe11b185417acb313b0910502
- fresh_challenge.py 68bc69f892802b754e8ba6b8eb64364d3ad419a0

## Reproduce
Python 3.13, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0, NetworkX 3.6.1.
In new directory run python graphlab.py data then graphlab.py G1/G2/G3 separately. Run qualify.py (original RF contamination reproduced deliberately; only baselines_corrected.json authoritative). Create strict/, copy graphlab.py and qualify.py into strict/ byte-for-byte; run repair.py in parent then graphlab.py G1/G2/G3 and qualify.py in strict/. Run baseline_repair.py and fresh_challenge.py in parent. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 for numerical audit and benchmark. Completed run resume checks hashes. Historical archive, weights, data and raw records in external ZIP.

Next H1 tabular reinforcement learning. Historical B2 archive anomaly, B5 writer linkage, F external natural-language qualification and institutional replication remain open. No automatic main merge/release.
