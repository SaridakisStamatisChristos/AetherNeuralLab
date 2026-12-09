# AetherNeuralLab — Campaign I: Neuroevolution and architecture discovery

## Scope and gate ledger

Parent H5 commit `b27d5ec920f6dba9c4bb53dac4280fc6f9fe88c5`. Parent archive `AetherNeuralLab_Campaigns_ABCDEFGH.zip` SHA-256 `af92dd38d6435fbca2fd5e969e057c88532a332fb6cf56826ca5260e0ed31d0a`, 98 manifest entries independently verified. Executed source commit `1ef129581ae0da4ff4ae08748f7d957bfe2cca33`.

| Gate | State | Evidence |
|---|---|---|
| I1 | VERIFIED_SCOPED | 4 objectives, 3 seeds, 256 calls per arm |
| I2 | VERIFIED_SCOPED | matched nominal MAC weight optimization: random, GA and gradient |
| I3 | VERIFIED_SCOPED | bounded architecture search, 96 from-scratch trainings |
| I4 | VERIFIED_SCOPED | multiobjective architecture search, 96 from-scratch trainings |
| I5 | VERIFIED_SCOPED | all candidate integrity, validation selection and budget checks; independent PyTorch replay; deterministic full rerun; frozen holdout and intervention |

## Accounting

195 new primary gradient-trained runs (3 fixed MLP + 192 NAS), 29,843 gradient epochs. 3 evolutionary weight-search runs and 3 random weight-search runs, 1,458 candidate evaluations, counted separately rather than inflating network counts. 1,983 saved weight vectors include 9 initial references, 324 gradient snapshots, 1,458 weight candidates and 192 final NAS weights. 192 NAS trainings share deliberately paired starts; 168 distinct NAS initialization seeds, 51 effective architectures. 24 independent architecture training replays covered 3,051 additional epochs. Full deterministic reruns duplicated all 21 search runs, 6,144 objective evaluations and 29,843 gradient epochs; reproduction not included in cumulative primary statistics.

Cumulative 604 primary conventional neural-training runs (601 from random initialization, 3 warm starts), 40,705 primary neural epochs, 45/60 locally scoped gates. Population-based searches tracked separately.

## I1: classical optimization

| Objective | Random mean best | GA mean best |
|---|---:|---:|
| sphere | 33.446956 | 2.404436 |
| rosenbrock | 17720.575333 | 250.799898 |
| rastrigin | 133.658691 | 46.989337 |
| trap | 1.666667 | 1.000000 |

256 objective calls per arm, objective and seed; four 12-dimensional objectives, 3 seeds, 6,144 evaluations. Known optima zero, discrete trap independently exhaustively checked over 4,096 states. All classical candidate vectors, lineage and scores retained. GA better mean best in these settings, not universal superiority.

## I2: exact nominal MAC-matched weight optimization

Fixed 6→16→2 tanh MLP, 146 parameters, 128 forward MACs/example; gradient update 288 MACs/example (forward, parameter gradients, hidden derivative, no raw-input derivative). 243 forward evaluations vs 108 full-batch gradient steps = 31,104 MACs/example, 7,962,624 per 256-example training run. Nine equal budget validation checkpoints, choose lowest validation loss. GA population ranked by train loss, validation only at fixed checkpoints; gradient candidate loss recorded before update. Both random/GA use same initial distribution including random biases. Not equal wall time or exact full arithmetic operations.

## I3–I4: architecture search

Search over width 4/8/16/24, depth 1/2/3, tanh/ReLU/softsign, input concatenation skip at later hidden layers. 16 candidates per run, 3 paired seeds per arm per campaign. Every candidate trained from fresh random weights for floor(40,000/gradient-MAC-per-example) full-batch updates; final validation scores and complete histories preserved. I3 evolutionary parent pool best four by validation NLL. I4 evolutionary pool Pareto nondominated candidates (clean and corrupted validation NLL, parameter count, nominal inference MAC). Random arms draw same search-space distribution. Primary champion minimum clean validation NLL; compact robust champion restricted to <=100 params and minimizes maximum clean/corrupt validation loss. All I4 fronts independently computed. Test accessed only after all selection.

| Gate/method | Test acc | Corrupt test acc | Shift acc | Test NLL | Fresh challenge acc | Mean params |
|---|---:|---:|---:|---:|---:|---:|
| I2 ga_weights | 78.91% | 82.81% | 18.49% | 0.55426 | 52.15% | 146.00 |
| I2 gradient | 78.91% | 84.64% | 15.89% | 0.53369 | 52.47% | 146.00 |
| I2 random_weights | 75.65% | 79.56% | 19.79% | 0.54897 | 51.37% | 146.00 |
| I3 evolution | 81.90% | 84.64% | 34.11% | 0.45027 | 66.93% | 218.00 |
| I3 random | 83.20% | 85.42% | 42.97% | 0.39742 | 71.29% | 122.00 |
| I4 evolution | 79.30% | 84.51% | 27.34% | 0.50303 | 59.77% | 411.33 |
| I4 random | 81.38% | 86.46% | 39.06% | 0.43121 | 69.14% | 122.00 |

I2 gradient and GA tie in test accuracy, gradient has lower test NLL. Random weight search has better test NLL than GA despite lower accuracy. I3/I4 random architecture search wins on clean accuracy, NLL and shifted accuracy in the means; no inference beyond tested budgets. I4 evolutionary fronts have more nondominated candidates in these runs, but front size does not establish dominance quality. Compact robust candidates are separately frozen and evaluated.

| I4 compact robust arm | Mean params | Clean test | Corrupt test | Shift |
|---|---:|---:|---:|---:|
| evolution | 58.0 | 79.30% | 83.85% | 27.60% |
| random | 76.7 | 80.21% | 85.42% | 40.89% |

## Dataset and intervention

1,280 nonoverlapping synthetic examples (256 train, 128 validation, 128 corrupt validation, 256 test, 256 corrupt test, 256 shifted). Original label is exact quadratic sign rule on coordinates 0–3. Coordinate 5 is correlated with the label in the original regime and reversed in shift. Corruption perturbs causal inputs after label creation. All 6 partitions are byte-row disjoint and label oracle exact on uncorrupted data. Separate 512-example uniform-input challenge with neutral coordinate 5, generated independently, no tuning.

Across all 21 frozen champions: original test accuracy 79.89%, flip coordinate 5 only 30.17%, mask coordinate 5 60.86%; 83.35% of predictions change on flip. The true label is unchanged by the intervention. Diagnostic rule-informed polynomial logistic model: test 94.53%, shift 96.09%; uses known causal coordinates and quadratic features, not a blind-search competitor. Exact underlying rule 100% on clean and shifted data. Raw-feature train-only logistic baseline test 78.52%, shift 16.80%. These results support investigation of invariant representations in K, not novelty or general mechanism claims.

## I5: independent qualification

| Check | Result |
|---|---:|
| Objective replay | 6144 |
| Maximum objective error | 5.821e-11 |
| Exact discrete exhaustive states | 4096 |
| Finite weight vectors | 1983 |
| Independent gradient/update checks | 516 |
| Maximum loss discrepancy | 6.661e-16 |
| Maximum gradient discrepancy | 4.996e-16 |
| Maximum gradient-update discrepancy | 1.110e-16 |
| Independently recomputed Pareto fronts | 12 |
| Frozen selected models | 38 |
| Held-out split/model evaluations | 114 |
| Independent full architecture replays | 24 |
| Deterministic full search rerun | 21/21 |
| All rerun weights byte-identical | True |

Independent PyTorch float64 forward and autograd vs hand-coded NumPy training. Audited all I2 update trajectories, all NAS final validation metrics, gradient agreement on each NAS model, budget/lineage/validation selection, 24 independent full NAS replays. Same-host deterministic complete rerun additionally reproduced all original candidate histories and weight bytes. Not institutional replication.

## Limitations and negative results

- One synthetic six-feature binary classification task; no external institutional replication or broad NAS superiority claim.
- I2 matching is nominal dense training-matrix MACs, excluding elementwise work, selection, RNG, mutation and memory overhead. Validation schedules equal; wall-clock cost measured but not equalized.
- I3/I4 use a per-candidate MAC ceiling; integer training-step floors create small realized budget differences. Architectures differ in number of gradient updates.
- Paired seeds deliberately share the first four architecture candidates and their initialization draws; 192 training runs, 168 distinct architecture initialization seeds. Not 192 statistically independent observations.
- Search space has 51 observed effective architectures; depth-1 skip bit is a redundant genotype. Random and evolutionary comparisons both include duplicates.
- Only six paired architecture-search comparisons (three per stage), no population-level significance claim. I4 Pareto front size is not a quality metric; parameters and MACs are correlated.
- All candidates retain complete epoch-level losses and final weights, I2 retains each candidate vector and gradient checkpoint; initial architecture weights reproducible from seed, not all intermediate NAS weights saved. Incomplete runs restart, completed runs hash-verified.
- Heldout test and corruption datasets generated by same primary source, held in separate file and not opened by training code. Fresh challenge independently coded, not independent provider.
- Intervention and polynomial baseline post-hoc diagnostics, no retuning or candidate selection based on test results.
- No end-to-end CUDA/Windows validation or full automated Aether Synthesis vendor qualification; native orchestration fallback. Historical B2 archive defect, B5 writer linkage, F external natural-language neural qualification and institutional replication remain open.

## Reproduction

Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, SciPy 1.17.0, scikit-learn 1.8.0; Linux x86_64. CPU single-thread BLAS. In a new working directory (avoid overwriting preserved evidence):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python evolve.py data
python evolve.py I1
python evolve.py I2
python evolve.py I3
python evolve.py I4
python audit.py
python reproduce.py
python challenge.py
```

I1 deterministic full summary; I2–I4 per-search atomic weights and result files, cached on exact source/data/config/weight hashes. Reproduction directory preserves complete rerun artifacts. All selected and rejected candidates kept. No prior training repeated.

## Exact executed source identity

- `evolve.py`: Git blob `9b1f823621eb5a1c91f3ca8994b843ef3750f814`; SHA-256 `dd1d61e28cac6ba0300ebd9b308e2d3a1d3ee3b2694ca0cca243e63f9500e647`.
- `audit.py`: Git blob `c8d6158baff29137ab3d5232550c7b21cb793ca9`; SHA-256 `61d5bd47ab0013c1efbe8464bfc33e6d9b2c65632cbaf142ecd448d9cc5d416a`.
- `reproduce.py`: Git blob `990ead927f8e6ff49fceec7b30a7c3c8a3741db0`; SHA-256 `1931d2ea4ec5298759027df73b0737e68504d19a9ed53aac2648816f1b3da7df`.
- `challenge.py`: Git blob `fcbd3554987b5c38330d8e1258d6c5fe9d0f3acd`; SHA-256 `d6af9c4d0a52b8ffb39d0e200e684296be475d0aa813c6148112f60b78b5f3e3`.

## Next checkpoint

J1 foundational neural memory. Preserve previous negative results and all scope gaps. No merge to main, release or expensive CI performed.
