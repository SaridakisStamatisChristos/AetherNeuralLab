# AetherNeuralLab — Campaign H: Reinforcement learning

Parent commit `addc20df3548d9433827340bbb06675811b9ae8c`; executed-source commit `e579b33003ad3438b34d2a7a4257c7e76ad425ce`. Parent archive SHA-256 `fb5bf5eae0dd995f47a7a3d7b76a9f1962bd94c1a18421db3f2253d07b709df7`. All 204 parent manifest entries verified, CRC clean. Parent ZIP preserved byte-for-byte.

## Scientific contract and scope

Five explicitly enumerated 5×5 stochastic finite-horizon MDPs. Actions N/E/S/W, blocked moves stay, goal +1, pit −1 (sparse variant pit 0), step cost −0.02 (sparse 0, costly −0.08); uniform random-action slip probability 0.1 (noisy 0.35). Horizon 20, discount 0.97. Shift variant moves goal 24→4 and wall 17→13, with terminal starts filtered. Goal/pit terminate; no bootstrap at horizon. Time is part of state for all models. Training starts 1,5,6,9,10,14,15,18,19,23; validation 2,8,16; evaluation 0,4,20 (remove invalid/terminal starts). Sets are disjoint as starting distributions, not as reachable states. Exact DP is used for validation and evaluation only; learning targets are sampled transitions/returns.

## Qualification ledger

| Gate | State | Evidence |
|---|---|---|
| H1 | VERIFIED_SCOPED | 9 independently seeded tabular agents; Q-learning, SARSA, every-visit Monte Carlo; exact finite-horizon optimal and uniform policies across five environments |
| H2 | VERIFIED_SCOPED | 6 randomly initialized DQN and dueling-double-DQN runs, target/replay networks, terminal/horizon masking; all weights and histories |
| H3 | VERIFIED_SCOPED | 9 randomly initialized REINFORCE, Monte Carlo advantage actor-critic and clipped PPO-style runs; greedy and stochastic policy evaluation, three seeds |
| H4 | VERIFIED_SCOPED | 9 sparse-reward DQN runs (6 scratch, 3 warm starts); count bonus, transfer, reward/transition/goal shifts; actual interaction and update counts |
| H5 | VERIFIED_SCOPED | 33 weight replays, 210 independent exact policy comparisons, 860160 Monte Carlo episodes, 500 deterministic transition cases, 4096000 sampled transitions, 4 bit-exact full training reproductions |

## Accounting

33 primary runs, 24 neural training runs (21 new random initializations + three warm-start sparse-transfer runs), nine tabular. 960 primary neural epochs and 360 tabular epochs, 312,948 sampled training interactions, 32,640 episodes, 130,451 update operations (table updates and optimizer steps are not equivalent compute). Four full deterministic reproductions add 32,404 interactions and 120 neural + 40 tabular epochs; recorded separately, excluded from unique-seed primary cumulative totals. Historical 385 neural runs plus 21 new random initializations = 406 original initializations; including the three fine-tunes, 409 neural training runs. 10,862 cumulative primary neural epochs. 40/60 scoped gates. No historical training repeated.

## H1/H2/H3: training and in-domain results

3 seeds (17,29,43), 40 outer training epochs each. Tabular and policy gradients collect 32 episodes per epoch; DQN variants collect 16 episodes per epoch and 24 minibatch optimizer updates. Tabular Q/SARSA alpha 0.25, epsilon decay; Monte Carlo every-visit running mean. Neural widths 48/48 tanh, one-hot state and time, Adam. DQN replay capacity 12000, batch 64, target copy every 48 optimizer updates, Huber loss; dueling variant uses double-DQN target selection. REINFORCE uses Monte Carlo discounted return, AC uses a learned baseline and MC value regression, PPO-style uses clipped ratio (0.8,1.2) with four full-batch passes, MC advantage, entropy regularization; no GAE. Checkpoint chosen by highest exact greedy validation return, first tie. All configurations have identical horizon and start split; schedules and budgets differ by family.

| Model | Parameters | Mean training interactions | Mean success ± sample SD | Mean discounted return | Stochastic policy success |
|---|---:|---:|---:|---:|---:|
| q | 0 | 12109.0 | 0.97511 ± 0.02406 | 0.63299 | — |
| sarsa | 0 | 12959.7 | 0.97254 ± 0.01144 | 0.63716 | — |
| mc | 0 | 13375.0 | 0.94101 ± 0.01641 | 0.53538 | — |
| dqn | 3844 | 6064.0 | 0.99820 ± 0.00118 | 0.72451 | — |
| dueling | 3893 | 5795.0 | 0.99663 ± 0.00438 | 0.75932 | — |
| reinforce | 3844 | 11856.0 | 0.84894 ± 0.25567 | 0.59658 | 0.96506 |
| ac | 3893 | 12598.3 | 0.89717 ± 0.14243 | 0.63621 | 0.93886 |
| ppo | 3893 | 8410.3 | 0.99905 ± 0.00022 | 0.76857 | 0.98909 |

Exact reward-optimal dense policy: return 0.7691196143, goal probability 0.9992580900; uniform random goal probability 0.1096144379. PPO-style greedy return is closest among H1–H3. REINFORCE weakest seed 0.553724 greedy success; stochastic mean 0.965063. Greedy selection can obscure stochastic-policy strength. Three seeds do not establish population-level significance.

## H4: exploration, transfer, and shift

| Sparse training method | Mean new interactions | Mean sparse success ± SD | Mean sparse return |
|---|---:|---:|---:|
| scratch | 6252.0 | 0.99918 ± 0.00014 | 0.86140 |
| count | 8982.7 | 0.83014 ± 0.14608 | 0.65934 |
| transfer | 5914.0 | 0.99895 ± 0.00017 | 0.85647 |

Count bonus = 0.15/sqrt(visit_count(state,action)), added to training rewards only. Evaluation always uses unmodified environment rewards. Transfer initializes from exact saved seed-matched dense DQN checkpoints (hashes in ledger); no external pretrained weights. Transfer used mean 5,914 new transitions vs scratch 6,252, but mean previous dense cost 6,064 makes total 11,978. Episodes/updates matched, not actual transitions; shorter successful trajectories also reduce transitions. No claim of fixed-budget sample-efficiency superiority. Count bonus worsens performance in this tested configuration, not a general exploration theorem.

| Frozen policy | Dense success | Noisy success | Relocated goal/walls success | Costly return |
|---|---:|---:|---:|---:|
| q | 0.97511 | 0.83487 | 0.02300 | 0.21723 |
| sarsa | 0.97254 | 0.80253 | 0.16556 | 0.22191 |
| mc | 0.94101 | 0.71173 | 0.29264 | 0.02574 |
| dqn | 0.99820 | 0.95015 | 0.01669 | 0.39624 |
| dueling | 0.99663 | 0.96803 | 0.01678 | 0.47777 |
| reinforce | 0.84894 | 0.89488 | 0.00039 | 0.21303 |
| ac | 0.89717 | 0.87647 | 0.00028 | 0.27254 |
| ppo | 0.99905 | 0.97395 | 0.01296 | 0.49288 |
| scratch | 0.99918 | 0.97464 | 0.15870 | 0.49301 |
| count | 0.83014 | 0.80670 | 0.01289 | -0.00346 |
| transfer | 0.99895 | 0.97112 | 0.00823 | 0.47524 |

| Exact optimal/uniform baseline environment | Optimal return | Optimal success | Uniform success |
|---|---:|---:|---:|
| dense | 0.769120 | 0.999258 | 0.109614 |
| sparse | 0.861604 | 0.999258 | 0.109614 |
| noisy | 0.651409 | 0.978862 | 0.109614 |
| shift | 0.738990 | 0.999286 | 0.086490 |
| costly | 0.493658 | 0.999258 | 0.109614 |

Goal relocation changes the task without giving agents a goal descriptor. The frozen policy has no way to condition on the relocated goal; the result characterizes non-adaptive transfer, not proof that RL cannot learn new goals. The shifted start set has two rather than three states. Cost change preserves transitions; returns change even when success remains constant.

## H5: independent qualification

Independent coordinate transition enumeration and full transition tensor checked all 500 primitive state/action cases across five environments. 500 stochastic cases × 8192 draws = 4,096,000 empirical transitions. Maximum frequency discrepancy 0.01372070. Bellman matrices independently recomputed; mass conservation, last-step target, terminal semantics checked. Forward occupancy propagation is algorithmically separate from training evaluator backward DP. NumPy/SciPy neural logits independently reconstructed across all 500 time/state combinations per neural checkpoint. Maximum logit discrepancy 7.09676232e-07; maximum recorded policy metric discrepancy 7.21582478e-08. All 33 saved checkpoints finite; parameter counts, source hashes, best validation epoch, monotonic history and transfer parents checked.

210 policy/environment comparisons × 4096 independent evaluation episodes = 860,160. All 630 scalar Monte Carlo comparisons (return, success, timeout) satisfy the predeclared corrected family tolerance 0.041408641 for probability and four times this for return. Initial count was 600 rather than 630; preserved initial audit and reran with corrected count. This is a conservative concentration check, not an external replication. Four selected full retraining runs in separate directory reproduced exact tensor values, exact serialized weights, histories and evaluation metrics.

## Negative results and limits

- Goal relocation and wall change destroy learned policies despite near-optimal in-distribution performance.
- Count-based bonus underperforms sparse DQN under this bounded setting.
- REINFORCE and actor-critic exhibit seed variability; stochastic and greedy metrics differ.
- Transfer uses fewer additional interactions but incurs previous training cost; no total-cost superiority.
- Audit initial simultaneous comparison count 600 corrected to 630; both audits passed, initial source and results retained.
- Single synthetic 5x5 finite-horizon family; initial state sets disjoint but reachable states overlap.
- Validation is exact model-based greedy policy selection, not purely model-free experimental pipeline.
- Episode and update schedules differ by family; actual interactions recorded; no strictly compute-matched ranking.
- PPO-style is clipped Monte Carlo advantage, not canonical GAE implementation; actor-critic uses Monte Carlo targets.
- Only selected four seeds/configs fully retrained; no independent institution or third-party environment; Gym/Gymnasium unavailable.
- No CUDA/Windows validation or full automated vendor qualification.
- Per-epoch histories, not full transition/gradient or optimizer-state histories; interrupted incomplete runs restart, completed runs hash-verified.
- Prior B2 archive defect, B5 writer linkage and natural-language external neural validation remain open.

## Reproduction

Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0. CPU Linux x86_64; one PyTorch thread. Run in an extracted working copy of H (avoid mutating preserved original).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python rl.py H1
python rl.py H2
python rl.py H3
python rl.py H4
python audit.py
python reproduce.py
```

Completed runs skip only when source, configuration and saved weights match. To reproduce from scratch, copy sources into a fresh directory; H4 transfer requires H2 first. No mid-run optimizer recovery; an incomplete run restarts. The `reproduction/` directory contains four actual reruns, not additional independent seeds. Source and artifact checksums in ledger and outer manifest.

## Exact executed source identity

- `rl.py`: Git blob `cfe77d6890687e4b92ba0a18a2b64037213bf476`; SHA-256 `42815757a9c4776df53c3306ca4a0519a69eafdef1a4e8e7ff8b0e8ab23e40e6`.
- `audit.py`: Git blob `51c87d3338e59cc2133d24d132a5bed56f558a22`; SHA-256 `58fe1abe07a3557b3e4a74cf8d20bbadef85c62c885c7e855a029aa43eb85ac4`.
- `audit_initial.py`: Git blob `8e6ecbe2b22dd874c4df9e5b785a116bde01765b`; SHA-256 `d4c9eac20c09e6ca63aaa15a1723d5834139c9998b84ab36568846b55bc00cd1`.
- `reproduce.py`: Git blob `ebbb47e39ddb2d07e5e15cdf308620063c23bb56`; SHA-256 `f9142ad315dc27549c8d68a808dbe2842010fbac28d0b7d4fe29604ffb1cad3b`.

## Next checkpoint

I1 neuroevolution foundations. Preserve all prior evidence and scope limitations. No merge to main, no release, no full CI. Native tool orchestration used; no claim of external multi-agent or automated vendor qualification.
