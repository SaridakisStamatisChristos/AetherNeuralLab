# Campaign M — completed CPU scaling pilot, broader programme partial

Parent L checkpoint bd343f28d546c226101eda754fc762b94d1ed829. Frozen protocol f233645017f20b0f0cd640b231652b697f4b8857; source pin ef48baecc31058f9d4a2ed15d4d58e346038394a before generation and training. Executed scaling.py blob c99a8b261b073fc117d791d5dafcc29bf789049d, SHA256 3c9dbb605e2d7db98420b178f6a1f15ddd15820cf6f94af3d2960887637fd73e, preserved at 2aa4ba5981d06ef868a9d9fd70f98c914552b1fd.

## Results
84 neural fits from scratch and 8 statistical fits, 426 epochs, 10,413,126 sample presentations. 188,940 observations/episodes across all partitions. 12 dataset hashes and 92 frozen run records verified. 39 memory fits, 27 diamonds, 18 MNIST. Largest model 407050 parameters. Cumulative 861 primary neural fits (858 scratch, 3 warm starts); 45311 heterogeneous epoch/step records.
Memory generator differs from L: two conflicting writes, distractors sampled with replacement; training noise .10, clean held-out queries. Four held-out populations of 5000 episodes at lengths 12,128,96,264. At 100000 training episodes all 12 SMV and stick fits (2 widths x 2 arms x 3 seeds) score 100% on all four strata, exact lookup also 100%. Content-only control approximately 48–51%. No claim of unseen key semantics or noisy-query robustness.

| Training n | Width | SMV repeat96 | Stick repeat96 | Difference pp | Crossed descriptive 95% interval pp |
|---:|---:|---:|---:|---:|---|
| 768 | 24 | 18.940% | 16.533% | +2.407 | [0.433,5.361] |
| 768 | 96 | 38.820% | 19.613% | +19.207 | [14.6595,23.5005] |
| 10000 | 24 | 70.9867% | 48.7467% | +22.240 | [16.78,25.78] |
| 10000 | 96 | 67.5933% | 42.9733% | +24.620 | [16.64,29.86] |
| 100000 | 24 | 100% | 100% | 0 | [0,0] observed ceiling |
| 100000 | 96 | 100% | 100% | 0 | [0,0] observed ceiling |

Three paired seeds, 4000 crossed bootstrap draws conditional on shared training data and generator. Descriptive only. Fixed epochs confound sample size with update count. Ceiling intervals do not establish population equivalence. Hypothesis of intermediate-budget advantage supported descriptively; higher attainable accuracy unsupported here. Next: fixed-update data/compute factorial and more difficult generative/real-world tests.

Real-world diamonds 53940 observations, split 43153/5394/5393, group-disjoint exact predictors. Full-data boosted trees USD RMSE 556.63; ridge 1132.04; width32 MLP mean 1293.54. At 2000 train, one MLP predicted $1.728e12 for $13387 row 24932 with table=95; preserved failure. Larger model not uniformly better.
Historical canonical MNIST 10000 test images re-split 6000/1000/3000; expressly exploratory, not untouched canonical evaluation. 6000 train MLP width512 93.933% vs logistic 90.333%; +3.60 pp. Width128 92.4%, width16 89.556%. No claim on canonical MNIST.

## Evidence
209 model/split evaluations, 1,017,969 saved-prediction metric checks, 120000 independent NumPy memory predictions and 3000 independent MNIST predictions without disagreement; 5393 price predictions numerical replay max error $0.03633. Separate exact lookup checks 20000; no duplicate episodes within/across new memory partitions. All audit checks passed on same host, not institutional replication. No additional retraining audit.

| Gate | State |
|---|---|
| M1 | PARTIAL_ACQUISITION |
| M2 | VERIFIED_LOCAL_PILOT |
| M3 | VERIFIED_LOCAL_PILOT |
| M4 | VERIFIED_LOCAL_PILOT |
| M5 | VERIFIED_LOCAL_AUDIT_EXTERNAL_OPEN |

Canonical full MNIST train, Fashion-MNIST, CIFAR-10/100, IMDb and WikiText-2 unavailable; DNS failure and no local caches. 1M/10M parameter runs unexecuted. No GPU or new expensive CI. Broader M remains partial; the prospective scoped CPU pilot is complete.

## Cumulative archive
AetherNeuralLab_Campaigns_ABCDEFGHIJKLM.zip
Bytes: 74356660
SHA256: 7f186a41857930b1d403fc501398c9d712ab4bad2a9367740bff2f59148f247e
215/215 manifest entries and CRC verified. Parent A–L archive byte-identical.
Report SHA256 8f6902fa60503042e7ea9026f1ea45ce1a8eb561c22d3e8edffaed01fef6eef7
Ledger SHA256 db70790f8fd659de918ea9a83973b5f74fe54fe39365de6bffcfe73ecc5da961
Audit SHA256 b7741026d743d37ae8e4a82ded0807b578790269ed5a21f342e11e1dc4d8b308; audit.py SHA256 8d20bf5602a9a5a6e0ac858ad928518c7d50db93b182098b534f58ec1807ec29; blob b493d2a7fcb98b3d35f62ee11091ac6b87f5fb48.
Seal SHA256 31d16a92aba40f59512b525e193c86b333b64fdd12213abe487d4ef986fec081
Freeze SHA256 4de6e2bf8e3035280a3fa2d710dc6ec3e5ea2b4f6a3e9c5c2f98ae0b55d5b9a3
Results SHA256 dc0c9ad44469ddf0851016ea53592d0c1691749f2712e2b2d9c8f49e8df59e83
Full data, weights, predictions, audit source, reports and manifests in downloadable archive; binary not published on GitHub. No new release or main merge authorized.
