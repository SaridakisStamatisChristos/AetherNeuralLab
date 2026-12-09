# Campaign I — qualified research checkpoint

Parent H5 commit: b27d5ec920f6dba9c4bb53dac4280fc6f9fe88c5.
Parent archive SHA-256: af92dd38d6435fbca2fd5e969e057c88532a332fb6cf56826ca5260e0ed31d0a.
Executed source commit: 1ef129581ae0da4ff4ae08748f7d957bfe2cca33.

## Qualification
I1–I5 VERIFIED_SCOPED. 24 classical search runs, 6,144 objective evaluations; 9 fixed architecture weight optimization runs; 192 NAS gradient-trained candidates; 195 total new primary gradient-trained neural runs; 29,843 primary neural epochs. Three GA population searches and three random-weight searches (1,458 candidate evaluations) tracked separately, not counted as individual trained networks. 1,983 preserved weight vectors (includes intermediate snapshots and 9 initial references). 168 distinct NAS initialization seeds because arms deliberately share first four starts. 51 distinct effective architectures. Cumulative 604 primary conventional neural training runs (601 from random initialization, 3 warm starts), 40,705 primary epochs, 45/60 locally scoped gates. Reproductions excluded from primary counts.

| I1 objective | Random mean best | GA mean best |
|---|---:|---:|
| Sphere | 33.446956 | 2.404436 |
| Rosenbrock | 17720.575333 | 250.799898 |
| Rastrigin | 133.658691 | 46.989337 |
| Trap | 1.666667 | 1.000000 |

256 objective evaluations per arm, objective and seed. Known global optimum 0; independent 4,096-state trap exhaustive oracle. No universal superiority claim.

| Stage/method | Clean test acc | Corrupt test acc | Shift acc | Test NLL | Fresh challenge acc | Mean params |
|---|---:|---:|---:|---:|---:|---:|
| I2 GA weights | 78.91% | 82.81% | 18.49% | .5543 | 52.15% | 146 |
| I2 gradient | 78.91% | 84.64% | 15.89% | .5337 | 52.47% | 146 |
| I2 random weights | 75.65% | 79.56% | 19.79% | .5490 | 51.37% | 146 |
| I3 evolution | 81.90% | 84.64% | 34.11% | .4503 | 66.93% | 218 |
| I3 random | 83.20% | 85.42% | 42.97% | .3974 | 71.29% | 122 |
| I4 evolution | 79.30% | 84.51% | 27.34% | .5030 | 59.77% | 411.33 |
| I4 random | 81.38% | 86.46% | 39.06% | .4312 | 69.14% | 122 |

I2 243 forward evaluations vs 108 full-batch gradient steps, 31,104 nominal matrix MACs per example, 7,962,624 per 256-example training run; equal nine validation checks; not exact wall time or total arithmetic budget. I3/I4 16 candidates per run, per-candidate MAC ceiling 40,000 per example, actual cost floors differ slightly. 3 paired seeds per arm per stage. Width, depth, activation, skip topology. I4 Pareto objectives clean/corrupt validation loss, size and MACs. Compact robust candidates <=100 params: evolution mean 58 parameters, 79.30% clean and 27.60% shifted accuracy; random mean 76.67 parameters, 80.21% clean and 40.89% shifted accuracy. Front sizes do not prove Pareto quality.

1,280 fresh primary synthetic examples in six exact-row-disjoint splits; held-out file excluded from training API. Independent 512-example neutral-feature synthetic challenge. Frozen winners show strong spurious feature dependence: flipping only feature 5 reduces mean accuracy from 79.89% to 30.17%, 83.35% predictions change. Mask accuracy 60.86%. Post-hoc diagnostic polynomial logistic baseline using known causal coordinates reaches 94.53% test and 96.09% shifted accuracy. Not a blind-search competitor. No test tuning.

## Audit
6,144 objective replays (max error 5.82e-11); 1,983 finite weight vectors; 516 independent gradient/update checks; maximum loss error 6.66e-16, gradient error 5.00e-16, update error 1.11e-16. 12 Pareto front recomputations, 38 frozen models, 114 split evaluations, 24 independent full architecture replays (3,051 epochs), 21 fresh challenge winner evaluations. Full same-implementation rerun reproduces every search history, all 1,983 vectors byte-identically, all 6,144 classical records and data bytes. Reproduction timing excluded; same host not institutional replication.

## Artifacts
Cumulative AetherNeuralLab_Campaigns_ABCDEFGHI.zip: 27,546,559 bytes.
SHA-256 98f1fdb03e6c76197929c2d093eadbd85c10c673f60b72630ede5521409813c2.
116/116 new archive manifest entries verified; manifest SHA-256 0da3e1210693e260132e4ec89cf253f9ff8a348423914606ce1aef6bc42ed09e.
Original A–H ZIP retained byte-for-byte; all 98 parent manifest entries verified. External downloadable binary archive, not uploaded to GitHub.
REPORT.md SHA-256 56d7b68bc6a67543b14f5ca280aaa4429ce622b64eccac623bd422c88c753922.
EVIDENCE_LEDGER.json SHA-256 b62714204b65b15cff06b3b6871388362203ce668f2663a2b4e152c0369c3950.
I5_audit.json SHA-256 799e88d3fd11de28063651bb3ca747d90100879740c74ce89eef87736ed430d3.
I5_reproduction.json SHA-256 212d8b79d113edebe5a3a1dce8535dc4353b5dbf2d2bf6083b84732c2e81d4da.
I5_intervention.json SHA-256 851a75cae8bd89252d07139902b6f4a98f537cdf691cbd65a08b36e6c503e8c2.

Exact executed Git blobs verified by readback:
- evolve.py 9b1f823621eb5a1c91f3ca8994b843ef3750f814
- audit.py c8d6158baff29137ab3d5232550c7b21cb793ca9
- reproduce.py 990ead927f8e6ff49fceec7b30a7c3c8a3741db0
- challenge.py fcbd3554987b5c38330d8e1258d6c5fe9d0f3acd

## Reproduce
Python 3.13.5, NumPy 2.3.5, torch 2.10.0+cpu, SciPy 1.17.0, scikit-learn 1.8.0, CPU Linux. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. In a fresh working directory run python evolve.py data, then I1, I2, I3, I4; then python audit.py, python reproduce.py, python challenge.py. Completed search runs require exact source/config/data/weight hashes. Incomplete runs restart. Every candidate and rejected configuration preserved, epoch histories and final weights, I2 every weight snapshot, not all intermediate NAS weights. Full deterministic reproduction also preserved in archive.

## Remaining scope
Single synthetic task, small search budgets, no broad NAS superiority claim, no strictly wall-clock matched methods, no independent provider/institution, no CUDA/Windows or full vendor qualification. Earlier B2 archive defect, B5 writer linkage, F external natural-language qualification remain open. No full CI, main merge or release.

Next J1 — foundational neural memory. Preserve previous negative results and all historical evidence.
