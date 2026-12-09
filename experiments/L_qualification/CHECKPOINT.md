# Campaign L — final local scientific qualification

Parent L0: a2758f77516fb30ef34125896ce1debcf6d1783b. Frozen protocol commit dabe0f5cb9561088b6017fbef24862836319ff7c, blob 50841d2ecb859bb16aeb9b45c6fdec2c766241c1. Supplemental design committed 062964bb1cbbfd301dd44f73236f8fd7403c3981 and execution-source hash committed 537397ef9483b154f0f32dbfbefda1bf7e869751 before dataset generation and training. Local data seal and checkpoint freeze verified; no independent timestamp on those local files.

## Results
100 primary neural fits, three statistical fits, five additional exact reproductions. 777 cumulative primary fits, 774 scratch fits and three warm starts. 44,885 heterogeneous epoch/step records (not a scientific performance metric).

| Primary comparison | Candidate accuracy | Control accuracy | Difference pp | Crossed 95% CI pp | Holm adjusted p |
|---|---:|---:|---:|---|---:|
| G MPNN vs logistic | 91.44% | 96.50% | -5.06 | [-6.76,-3.42] | .0078125 |
| I gradient MLP vs logistic under shortcut reversal | 16.375% | 16.00% | .375 | [.025,.745] | .01171875 |
| J bank vs attention, conflicting duplicate | 99.99% | 50.19% | 49.80 | [48.02,51.58] | .0078125 |
| K SMV p=1 vs stick-breaking, fresh96 | 88.905% | 75.265% | 13.64 | [12.31,15.015] | .0078125 |

J and K exceed the prespecified +5 pp practical threshold. I does not. G candidate underperforms the simple baseline, with interval crossing -5 pp. E causal intervention all ten exactly zero; all ten bidirectional nonzero. E mode accuracy 88.58 vs 91.31%, difference -2.73 pp, interval [-21.29,15.64]. No causal interpretation of aggregate performance gap. SMV exact lookup 100% on all clean L retrieval populations; SMV p=1 ordinary128 +.50 pp, weak128 +4.16 pp, coherent264 +5.685 pp with interval [4.80,6.715] crossing practical margin. Original K squared-SMV hypotheses remain failed. G fresh test overlaps historical G by 80/1000 unrooted isomorphs; new partitions mutually disjoint. Post-hoc nonhistorical subset n=920 difference -5.44565 pp, interval [-7.3043,-3.6845]. J length64 bank 22.59% vs last8 22.70%; full buffer and attention 100%. I mechanism-informed polynomial reaches 96.05% shift; exact rule 100%.

## Gates
- L1 VERIFIED_LOCAL_HISTORICAL_INTEGRITY: 22 distinct nonempty ZIPs, 1757 recognized manifest hashes, 502 PT files, 4435 finite tensors, 135 NPZ files; 49/50 distinct historical Python source blobs matched, superseded F scorer archive-only. Known B2 empty nested ZIP and malformed historical MD5 preserved.
- L2 VERIFIED_LOCAL_PROSPECTIVE_EXECUTION: 25 sealed dataset files, 25,206 rows including paired views, 100 neural fits and 3 statistical fits; all selections frozen before evaluation. 5 full repeat fits exact.
- L3 VERIFIED_LOCAL_STATISTICAL_ATLAS: 10,000 crossed paired bootstrap replicates, 1024 exact sign permutations, Holm across four primary families, E semantic invariant separately. Conditional on fixed train sets/generators, sign symmetry for randomization; no pooled accuracy.
- L4 VERIFIED_DRAFT_ARTIFACTS: consolidated manuscript, atlas, restricted theorem ledger, negative results, data/model cards, reproduction instructions and novelty analysis.
- L5 PARTIAL_EXTERNAL_QUALIFICATION: local replay verified 310 model/split replays, 1,060,040 predicted classes, one non-primary near-tie disagreement (E causal seed127 example1098 token10); 38,004 baseline prediction checks, max sampled logit error 1.120624613e-5, max NLL discrepancy 1.256812779e-6. All 5 selected repeat fits byte-identical weights and histories. Shared host; provider independence, institutional replication, full automated vendor stack, formal checker, Windows/CUDA qualification, raw Claude logs, B5 writer linkage, F external natural-language qualification, online apt and global novelty unresolved. Sieve Attention is relevant untested prior art. No publication-ready novelty claim.

## Exact downloadable final archive
AetherNeuralLab_Campaigns_ABCDEFGHIJKL.zip
35,236,800 bytes
SHA-256 1da4fd5316069ceca7f278e407e1708f9b4f08b66dd54f384e2a8f1edc224738
298/298 manifest entries verified; manifest SHA-256 530bf1e2939fd78e47c43a763b76e38580badf46d76e46103e29514363d30165.
Parent A–K+L0 ZIP preserved byte-for-byte, SHA-256 ca8a4f131c73e09530e1965da53efbfd3aa00ec2d61dd7102cc06a2f3c76e6ff.
Final binary is delivered externally, not yet published on GitHub. No new release or main merge authorized.

| Artifact within L/ | SHA-256 |
|---|---|
| REPORT.md | cd879ee76991e1e4562c1e71b482daab1739a1762fb7bf4f8eb983a6a575cca2 |
| MANUSCRIPT.md | c63fd6876465fb7f5bb72a4809ea523f6f5675c202d1e66ba363e587bce55001 |
| EVIDENCE_LEDGER.json | 03f3dee0a676ff8414cfe870c1d828d816bca0282d8f84c6943aec971eb9b709 |
| BENCHMARK_ATLAS.md | 237c49436c0a29adbd691e3f255747f39e85b33b463fc08bd34201ae5a28384f |
| THEOREMS.md | 224aec658378190e2b8c696693fb12f16cd41e1c07856b72781f98f72581d5c2 |
| NEGATIVE_RESULTS.md | 7a7fd4a244af3cf2b1bd91182aface52b0ee129a1569166e22107c482b93062d |
| REPRODUCTION.md | 370e3b838cad21ab6eefd7eed11116ff5a2f603e83eb6f3e4ecd997c7a3fae78 |
| seal.json | 2d625c99ec879ca7672aa998af1ea0416b7756279173fc82cbe09da9b217e792 |
| freeze.json | b4cd9a4154188f544f7632a68b0d05ff4fba02578cb0df4083771913eefe51fd |
| L3_statistics.json | a8b666f9179c59af207693013634531bad6b2b6762e48818ccb2c8ff1b8ec2c1 |
| L5_audit.json | 0ae5c074e094965f690419a3cc0ed85e1df3f2ba0bf2752f5ccf016ca7455654 |
| L5_reproduction.json | 1cc400bddaa0c9c6bc730f1444ca8a8aed3e37cdffb5d9794d167ae16dc0a515 |
| L5_sensitivity.json | a111b9631d45512234917aa0b1f076e99d31ce0018afc7db5b321339f32628a0 |

Executed sources: lab.py 12908eda7488d046659a2b36842b73d78719c5bd; audit.py 0aa63219125c8a50141161951cdbd8a16ca89d80; analyse.py 7edc383803090991365a9b98f9b62d601a2c18c3; history.py ce94cbc9843dbd54d39c4c4c0f2e0cc942f8a405; sensitivity.py a883c0bf3d89bf8947091fdcb5dfcf9872f75a89. See archive reproduction manual for fresh-run commands and exact evidence.
