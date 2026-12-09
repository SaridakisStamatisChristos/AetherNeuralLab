# Campaign H — qualified research checkpoint

Parent G commit: addc20df3548d9433827340bbb06675811b9ae8c.
Parent archive SHA-256: fb5bf5eae0dd995f47a7a3d7b76a9f1962bd94c1a18421db3f2253d07b709df7.
Executed source commit: e579b33003ad3438b34d2a7a4257c7e76ad425ce.

## Gate status
H1–H5 VERIFIED_SCOPED. 33 primary training runs: 9 tabular, 24 neural (21 random initializations + 3 warm starts). 960 neural and 360 tabular epochs; 312948 training interactions, 32640 episodes, 130451 updates. Four selected deterministic full reproductions add 32404 interactions, 120 neural and 40 tabular epochs, counted separately. Cumulative 406 original initializations, 409 neural training runs including fine tunes, 10862 primary neural epochs, 40/60 scoped gates. No institutional replication, full CI, main merge or release.

| Model | Dense success | Dense return | Noisy success | Relocated goal/walls success |
|---|---:|---:|---:|---:|
| Q | 97.51% | .63299 | 83.49% | 2.30% |
| SARSA | 97.25% | .63716 | 80.25% | 16.56% |
| MC | 94.10% | .53538 | 71.17% | 29.26% |
| DQN | 99.82% | .72451 | 95.02% | 1.67% |
| Dueling double DQN | 99.66% | .75932 | 96.80% | 1.68% |
| REINFORCE | 84.89% | .59658 | 89.49% | .04% |
| MC actor-critic | 89.72% | .63621 | 87.65% | .03% |
| Clipped PPO-style | 99.90% | .76857 | 97.39% | 1.30% |
| Exact optimal | 99.93% | .76912 | 97.89% | 99.93% |

Five synthetic finite-horizon grid MDPs, three seeds, horizon 20, gamma .97. Exact validation and evaluation only; sampled learning targets. Initial distributions disjoint; reachable states overlap. PPO-style uses Monte Carlo advantages, not GAE; families not strictly compute-matched. Greedy REINFORCE and AC results hide stronger stochastic-policy success (96.51%, 93.89% respectively).
H4 sparse DQN scratch/count/transfer goal success 99.92/83.01/99.90%; mean new interactions 6252/8982.7/5914. Transfer also incurs 6064 mean previous training interactions; total 11978, no total-cost superiority. Episodes and updates matched, transitions vary.
Frozen agents cannot adapt to goal relocation and changed walls without goal conditioning; retain negative result.

H5: 33 finite checkpoint replays, 210 independent exact policy comparisons, 860160 fresh rollout episodes, 500 deterministic state/action cases, 4096000 empirical transition samples. Max logit discrepancy 7.09676231558376e-7, max exact policy metric error 7.215824782136337e-8. 630 scalar rollout checks. Initial audit comparison count 600 corrected to 630, both audits passed, original preserved. Four full reproductions byte-identical weights, exact histories and metrics.

## Artifacts
Cumulative AetherNeuralLab_Campaigns_ABCDEFGH.zip, 20136653 bytes.
SHA-256 af92dd38d6435fbca2fd5e969e057c88532a332fb6cf56826ca5260e0ed31d0a.
98/98 new manifest entries verified; manifest SHA-256 64acfcb90d36ace8316addc6909ad0cd03ab176172a2011436e1edbe826de5d6.
Parent ZIP retained byte-for-byte; 204 parent manifest entries verified.
External downloadable archive; binary archive not uploaded to GitHub.
REPORT.md SHA-256 c57698769540352a108dd4fb413eaba1125a76c712304ebc99eb6a59d6716905.
EVIDENCE_LEDGER.json SHA-256 61f7dffb5dffafbd609ad12784fdc06bbd43c98cf7a3abce0053478a5b3d194e.
H5_audit.json SHA-256 64a8d43ddf0a57edbf8bb66c23621055f836d881a3de13c7bfa7fea32bd5ce2c.
H5_reproduction.json SHA-256 2705775787cbcd59abe5c8fe7714b11b3282d1605e5bf81746f80a1486c7df6c.

Exact executed Git blobs verified by readback:
- rl.py cfe77d6890687e4b92ba0a18a2b64037213bf476
- audit.py 51c87d3338e59cc2133d24d132a5bed56f558a22
- audit_initial.py 8e6ecbe2b22dd874c4df9e5b785a116bde01765b
- reproduce.py ebbb47e39ddb2d07e5e15cdf308620063c23bb56

## Reproduction
Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0, Linux CPU. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. In a fresh working directory run python rl.py H1, H2, H3, H4 sequentially, then python audit.py and python reproduce.py. H4 transfer depends on H2. Completed runs skip only when source, configuration and saved weights match. Incomplete runs restart. Per-epoch histories, not full transition/gradient or optimizer state histories. No third-party environment validation (Gym/Gymnasium unavailable), independent institution, native Windows/CUDA qualification, or full automated vendor qualification. Historical B2 archive defect, B5 writer linkage and natural-language external neural validation remain open.

Next I1 — neuroevolution foundations. No main merge or final release without explicit approval.
