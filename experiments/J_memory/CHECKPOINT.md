# Campaign J — scoped research qualification and continuation

Parent I5: c34afaf575282c61f65b3e13aa7c4f6a4ccca91a.
Parent archive SHA-256: 98f1fdb03e6c76197929c2d093eadbd85c10c673f60b72630ede5521409813c2.
Verified source/dependency commit: 433973c5d2862061d94c9d7e0460ea25630134f0.

## Qualification

J1–J5 VERIFIED_SCOPED. 33 primary random-initialization runs, 960 primary epochs; 3 selected deterministic reproductions and 80 reproduction epochs counted separately. Cumulative 637 primary neural training runs, 634 original initializations, three prior warm starts, 41,665 primary epochs, 50/60 scoped gates. No institutional replication.

| Family | Parameters | 8 entries | 16 | 32 | 64 | Conflicting duplicate | Fresh24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | 2192 | 13.96% | 11.98% | 11.98% | 12.92% | 11.25% | 10.68% |
| GRU | 4400 | 18.54% | 15.21% | 14.27% | 13.02% | 18.65% | 16.67% |
| LSTM | 5504 | 22.40% | 18.85% | 15.83% | 11.35% | 18.96% | 17.84% |
| Attention | 681 | 100% | 100% | 100% | 100% | 50.94% | 100% |
| Bank | 683 | 100% | 54.79% | 32.29% | 19.69% | 99.90% | 42.84% |
| NTM-style | 1691 | 100% | 56.98% | 31.56% | 19.06% | 99.48% | 41.28% |
| Full explicit buffer | 0 | 100% | 100% | 100% | 100% | 100% | n/a |

J1/J2: three seeds, 20 epochs, random episodic values, 3,040 exact-episode-disjoint examples, 256 fresh length-24 examples from separately authored synthetic generator. Memory banks use eight slots with known circular location schedule, learned shift and temperature; NTM-style learned erase gates, not full canonical NTM. Logical retained state is not measured peak memory; implementation materializes sequence projections. Not compute/parameter matched. Uniform chance 12.5%. Full explicit lookup remains a strong algorithmic baseline.

Proof: order-free content attention computes a sum of softmax-weighted pair representations invariant under pair permutation. Swapping the distinct values of duplicate-key writes leaves pair multiset unchanged but changes the last-write target; therefore balanced paired accuracy <= 50%. Three checkpoints replayed on 320 pairs each: paired accuracy .4984375, .5, .5; max logit difference 8.88e-16. Established restricted mathematical limitation, not novelty claim.

J3: 90 conditions, 2,880 cues, three seeds, independent/correlated 64-bit patterns, 4–64 loads, 0/10/25% corruption. Hebbian asynchronous recovery at 10% noise for independent patterns: 100/78.125/31.25/0/0%; explicit nearest 100% in those conditions. Correlated 64-load/25% noise: Hebbian 0%, nearest 72.92%, one-step softmax 26.04%. All 8,005 energy steps reproduced exactly; symmetric zero-diagonal energy difference -(new-old)*local field <=0 for sign update. No general capacity or convergence-time claim.

J4: two distinct binary rules on same input. 20 epochs per phase, three seeds. Shared-head mean A before B 99.22%; after B naive/replay/EWC A accuracy 66.93/69.97/67.45%, B 78.73/75.52/78.21%. Shared-head equal-task mean accuracy bound (1+agreement)/2 = 73.177% on paired test. Post-audit task-ID controls A before B 98.87%, naive after B A/B 66.23/79.95%, replay 74.13/86.63%. Replay 64 examples; EWC empirical diagonal Fisher, lambda 20. Both-task validation available for phase B selection. Extra replay compute not matched. J4 primary runs executed before J3 independent batch; no cross-dependency. Post-audit control is diagnostic, not prospective untouched-test evidence.

J5: 33 primary weight files, 48 model/phase snapshots, all finite; 234 independent numerical primary metric comparisons + 48 conditioned comparisons = 282. 8,640 associative retrieval output checks and 8,005 integer-energy transitions. Max logit discrepancy 1.3867553423363432e-05; max primary NLL discrepancy 1.7818190230500797e-06; control max NLL discrepancy 3.2661996218763534e-07. Three full training reproductions byte-identical weights, exact histories and metrics. Same host, separate numerical implementation and separately authored synthetic generator, not independent institution or empirical data provider.

## Artifact identity

AetherNeuralLab_Campaigns_ABCDEFGHIJ.zip: 28,705,617 bytes.
SHA-256: 37612d3a04070ae2e82f10ad0255a27cda1035a70ff0a316ee9dea78e7b7b72f.
125/125 new manifest entries verified; manifest SHA-256 2611796ea10c2ecb7e011f8dedbfb394f79b3cbb31fe32913a5a79a6bfd38670.
Parent ZIP byte-for-byte unchanged; 116 parent manifest entries verified.
External downloadable evidence archive, not uploaded as GitHub release.
REPORT.md SHA-256 9d9e1d637f06ad34ed8117811d3fe72bdae99c3d61a335a022caf1cda6a4236d.
EVIDENCE_LEDGER.json SHA-256 e63f3b16194e25cc833853d52b3e18cdddde22fa7ff8d34ca654449cc6531628.
J1_summary.json 0511f9e45e0e4b6969dcd3f4e1ccd5ca18f29111ed3664b137d77b2ae96ccfde.
J2_summary.json 082395c5dccab73e4281d36162e62d3619ee16612dff337daa4a695c31c800e6.
J3_results.json 3bb92406424691514ea2c18aa46d97191854ddb51fd188460afad04a346f4de8.
J4_summary.json 5374e79a65dea81ca3bc0b1bc848d1c256644d1a8e658681b7e9df6c3632d7d4.
J4_conditioned.json f1e37e23c4b052d5da8984476fe2c3590a887f169ed6eade1a25dd3911786ab3.
J5_audit.json f4233fcb6a523aa20a61a0e8598bf4f7ffb8ba7afbba2346eb632944e8014647.
J5_reproduction.json 4e8b70af2a9a3af338b9c81f2e28e72ca27b7d7e372424a77f49d0787c63caa5.
control_integrity.json b5901821609c65cc5294ad80dafe1bb995aeda3f5dd6bf384dd7d5ba92ed4fca.

Exact executed Git blobs verified by readback:
- memorylab.py 6dd0a9767f57ea7eb636bae7d099db2fcb1c3a08
- associative.py 25be4ef819f0ce156cd09eff0329637b87df1bcc
- audit.py 985c74d8049a7fb7049bf0c150321bab3feef623
- controls.py 88611f4404ac75f7a6cf0a32e98843d210d8d8f5
- control_audit.py 6eef93f5a6a86062cab2dc924fe470e0399f6c51

Reproduce: Linux CPU, Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. From fresh directory run python memorylab.py data, J1, J2; python associative.py; python memorylab.py J4; python audit.py; python controls.py; python control_audit.py. Complete run resume verifies source/data/weight identities; incomplete runs restart. No optimizer state continuation. All raw data, weights, epoch histories, audit records, reproduction runs and prior archives in cumulative ZIP.

Remaining: empirical external dataset, institutional replication, parameter/compute matched comparisons, Windows/CUDA validation, full vendor qualification, historical B2/B5 and F external natural-language gaps. No main merge or release. Next K1: use A–J positive/negative evidence, prior-art assessment, candidate bank and prespecified falsifiers before original architecture experiments.
