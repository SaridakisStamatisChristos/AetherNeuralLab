# Campaign N — final local mechanistic checkpoint

Parent M10 94be6147fb276c3ef1ff9f9070e0e67a6ba4fd00. Parent cumulative archive SHA256 7c88030185ae6a6b948f8b7fc30d02516a62ba3afb4f260082d295f1f10d73ca.
Prospective N protocol 9617aac7599090444e2977019229ba229f699041, blob 8d0f29040fd370f31357841487bb5d9c9896b96f; N4 addendum f40ef7db1a6a6d7b2ee80def070ebd5c460c59af, blob 8e4298b66a8a6542cbb9586a0985d67721a243f5; N5 addendum 087aed2a0c7bc7254d296e4c9034ad0cfeade439, blob 6bd3a493c3bdb239ca1f3a5c74ea263b744c2230. Each protocol committed before corresponding new data and scoring/training. Seals and freezes local, not independently timestamped.

## Scientific verdict
N1–N6 executed. Narrow allocation mechanism supported; broad SMV superiority falsified by stronger existing filtering-based operator. No claim of global novelty, universal convergence, causal effect of data size or natural-language performance. The prior M8 failed primary remains failed.

- N1: product vs maximum raw survival identity and gradient locality; 112 formula and 1000 gradient checks, max discrepancy 1.11e-16. Coherent wrong-value counterexample at a=.9,d=.08,c=32: raw target stick .0624386, SMV .828; normalized target .0628748/.259594. Neither dominates wrong class. Post-execution identity-decoder independent uniform value SNR derivation: exponential decay for product vs inverse-square-root decay for max, not universal accuracy theorem.
- N2: all 1442 historical manifest hashes, 1000 checkpoint weight hashes, 200 trajectory records, seven dataset identities, source and freeze hashes verified. All 1000 models diagnosed; gate distributions all 2000 historical repeated-distractor episodes per model, allocation/decoder statistics first 256, gradients first 32, geometry 256 queries at Hamming distances0–12. Width24/u200 mean near-miss gate 768=.04864/.05386 (stick/SMV), 100000=.08249/.08415. Width96 reverses (.06673/.08936 to .05783/.07337); intermediate cells nonmonotone. Claude's width24 diagnostic reproduced; dataset-size causation and universality not established.
- N3: 2000 new bases, 200 origins, 60800 intervention conditions, 121600000 correctness entries (correlated views, not independent samples). Primary common-gate/decoder D at d=.08 c32 = +68.2125pp, crossed 95% CI [66.3474,70.0751], exact paired p=.001953125. Stick 31.7775% vs SMV 99.99% from 100% c0. Native stick drop 28.775pp CI [23.7549,33.055]; SMV drop 5.295pp CI [4.55,6.165], strict <=5pp equivalence NOT ESTABLISHED. D08-D05 +62.07pp CI [60.1749,63.9751]. Holm diagnostic three zero-null supporting p=.005859375; margin gates use intervals, not zero-null p. Coherent clamped .08 c32 both 0%, fixed-length and permuted controls preserve directional effect. N3 supports direct allocation response, not causal mediation of dataset size. 
- N4: 120 matched primary neural trajectories, 240 frozen checkpoints, 94080 optimizer updates, 48168960 training presentations. 100000 train, 5000 val, 10000 new test episodes. Two widths24/96 (682/2698 params), ten seeds, six arms (normalized stick, SMV, raw stick, thresholded stick, recency-softmax, Sieve-equation adaptation), hard recency on frozen stick/SMV plus exact raw oracles. At width24/u200 repeat96/coherent264/noisy96: stick 71.595/61.86/83.26%; SMV 92.51/60.87/91.62%; raw stick 71.775/61.82/83.385%; threshold 80.65/78.10/89.10%; recency 100/5.625/98.815%; Sieve 100/100/99.895%. Sieve wins short-validation selection by 100% tied accuracy and lower NLL at both widths. Sieve is clean-room CPU adaptation of early published equations5–7, shared cosine scoring, discrete entmax1.5 support with detached mask; original code/license and full final paper not recovered, not full published Transformer reproduction. Stick GPU repo Apache-2.0, no code copied. One-point fixed grids, no broad optimality claim. Threshold fallback retains maximal scores on empty support, fixed before training.
- N5: 2000 fresh independent bases (1000 per length512/1024), seven paired views per base, four overwritten keys, 120 frozen origins, 2800 evaluation rows. Prespecified Sieve minus SMV width24/u200 L512 near2 random = +83.91pp [75.64975,88.579999], p=.001953125, 100 vs16.09%. Secondary SMV random minus coherent +16.09pp [11.42,24.35025], coherent0%; both pass prespecified practical margins. Sieve 100% clean mixed L1024; mixed noisy roughly52–58%, nearest raw oracle97.7%; selected hard filter may be stronger in noisy cells. Conditional support invariant 500 fixtures exact zero change. No universal Sieve claim.
- N6: all 121600000 N3 correctness entries, 3210000 N4 and 2800000 N5 saved class-metric checks. Separate reference replays 2560000 N3 correctness decisions, 640000 N4 full classes, 35840 N5 full classes, zero disagreements; float64/float32 raw errors <=2.78e-16/1.35e-7. 139700 entmax support elements per implementation versus independent bisection, zero disagreements. Four repeat fits, all eight checkpoint hashes and validation metrics exact. Shared host; external institutional replication, Claude raw logs, formal checker, final Sieve code/Transformer reproduction, Windows and GPU qualification remain open.

| Gate | State |
|---|---|
| N1 | VERIFIED_RESTRICTED_MATH_AND_NUMERICAL |
| N2 | VERIFIED_LOCAL_CHECKPOINT_DIAGNOSTICS |
| N3 | VERIFIED_LOCAL_PRIMARY_PASS_NATIVE_FLATNESS_NOT_ESTABLISHED |
| N4 | VERIFIED_LOCAL_EQUATION_ADAPTATIONS_FULL_PAPER_REPLICATION_OPEN |
| N5 | VERIFIED_LOCAL_PROSPECTIVE_GENERALIZATION_SIEVE_ADVANTAGE |
| N6 | VERIFIED_LOCAL_AUDIT_EXTERNAL_OPEN |

## Exact executed source identities
mechanism.py dc590815632328af102b071da75e0fc09c9c5413; intervene.py 71f3a103a29027fb50bf76bc61fea7a3e6a1eea2; baselines.py a04e2ba619e6acfa966e1acf53e705a18324b41b; generalize.py 318dc04ffcbac58209e3ded9e8c9b01b977c24c9; audit_n.py 9c74e88e2c2c720332c1a38dc45d3948759818ae; audit_competitive.py e97dbefdf69bec37224f459b2fe16c9254a7a9c0; reproduce_n4.py 40a228a7ec75a12ad3b5ca1fc11a10697db97244. Source commit 62ea05419d50e2a758f2386094d37c6fb01dc19c.

## Cumulative research archive
AetherNeuralLab_Campaigns_ABCDEFGHIJKLMN.zip
170571372 bytes
SHA256 3ae22bf1dbf646670bd304fc164bf3c7b03fd9086866ec25e556219c06fafae1
1187/1187 manifest entries and CRC verified. MANIFEST.json SHA256 799b6bf5f2c9b0036b341c226801e9f834115b6135adf963fe6d1628f7f91ddc.
The parent M6–M10 ZIP is preserved byte-for-byte.
N/REPORT.md SHA256 7bde8770c2fef4e0c86c927ed4a3ae8ce57a9ec532a9405092ce526b39303f47
N/THEOREMS.md SHA256 81484c0462644e35e454485c997d546f561c96bad2fa9760d537e10931d54753
N/EVIDENCE_LEDGER.json SHA256 8bf03116b593ee2da73f12d00218aea4d9f325dccefbce1b03a0f74d13b9fbab
N/REPRODUCTION.md SHA256 0389ade35b0729d8dd1686306233f0314166270025de0c10a2cb31c5c2c28c56
N3_statistics.json 4074f4acb58efe4e6e5048e15eed4c99619f698a7af6856f9f7aae38ecadc9dd
N4_results.json d47057bb28efef41f63a1dda58bf9cdd389ff433cf1fa0d5e8897fb22681589e
N5_statistics.json d8b463876861ee3eb350ba51659718454ca2ee5b99be1d8d004c61512d2642c1
N6_competitive_audit.json 6925dc0d43adc0d6419bf49989e3f8b0699313c899dd5e7f68533fcbf0b91357
N6_N3_audit.json dde583c4f5451f7f7cd4ad955d68f3888acfed13d1e5292a121aef3fec92641c
N6_repeat_fits.json 6b841016d2a4b40eaa228e5befd88f4001d1a5840810c226a7de9b1fd71eb016

The archive contains exact frozen protocols, all data, weights, per-episode gate arrays, predictions/metrics, audits, proofs, reproduction manual, and execution sources. Extract nested parent into sibling M6-M10/ next to N/; see N/REPRODUCTION.md for full clean run. Observed Linux CPU Python3.13.5 Torch2.10.0+cpu NumPy2.3.5 SciPy1.17.0 pandas2.2.3 sklearn1.8.0. Fork worker launch not native Windows-qualified. Final binary externally delivered, not published on GitHub. No expensive CI, main merge, new release or Campaign O training.
