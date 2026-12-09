# C5 / D5 / E5 — external qualification repair

Parent E5: cb0b82e051d2a0a4e641dbfb977e09fc3efa497f. Historical A–E archive preserved byte-for-byte, SHA-256 48458f06bb1f6f4bf6fa588c3324af43f1d0ce2cde772c1b63f28ceb2f1d38a9. C, D, E manifests reverified (568, 227, 103 entries respectively).

## Evidence ledger (supersedes only external-acquisition status)

| Gate | State | Acceptance evidence |
|---|---|---|
| C5 | VERIFIED_SCOPED | 45 frozen neural models and 10 classical configurations, 10,000 independent MNIST examples, 440 reconstruction and 220 quantized reconstruction replays |
| D5 | VERIFIED_SCOPED | 12 frozen D1 classifiers evaluated on all 10,000 independent examples, independent numerical replay; D2–D4 historical synthetic evidence retained |
| E5 | VERIFIED_SCOPED | 9 frozen E1 classifiers evaluated on all 10,000 independent examples, independent numerical replay; E2–E4 historical synthetic evidence retained |

Research qualification means execution, reproducibility and honest characterization, including failures, not successful cross-domain generalization. No positive accuracy threshold was specified. Generalization performance: POOR. No institutional replication or universal superiority claim. Historical B5's independent acquisition test remains outside this repair. No model retraining; cumulative count remains 274 neural networks and 8,762 epochs. Programme count 25/60 gates qualified within their stated scope.

## Data provenance

Canonical MNIST test data (NIST-derived independent acquisition), 10,000 images. Acquisition-only GitHub Actions run 48275037624 succeeded; artifact 16268524321. Compressed file MD5 and SHA-256 checked, IDX shape and class histogram checked. Archive SHA-256 1cced177584b58591ccc78e47400438a01719e622068e51975018ae4ea8a32db.
Images SHA-256 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6.
Labels SHA-256 f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6.
Source https://storage.googleapis.com/cvdf-datasets/mnist/. Credit Yann LeCun, Corinna Cortes and Christopher J. C. Burges, derived from NIST digit collections.

Primary preprocessing fixed exact area average 28x28 to 8x8, divide by 255, float32; independently checked via doubled-grid block sums. Zero exact overlaps and zero rounded 17-level overlaps with all 1,797 original UCI digits. Writer identity linkage unavailable. Classical probes refit on original 1,077 training rows only. No external fitting. Preprocessed inputs plus labels SHA-256 5650c2efec2da81f513a278baa2110cdb1496f669639b4228d1626c1dbf04d0d.

## Negative results

| Group | Original held-out accuracy | Primary external accuracy | Exploratory crop+peak |
|---|---:|---:|---:|
| D RNN | 93.89% | 14.75% | 40.60% |
| D LSTM | 89.54% | 20.64% | 39.97% |
| D GRU | 92.22% | 23.91% | 40.05% |
| D MLP | 96.39% | 21.62% | 44.13% |
| E attention | 93.52% | 23.61% | 40.26% |
| E GRU | 93.06% | 24.46% | 43.45% |
| E MLP | 96.30% | 20.76% | 45.07% |

Original-training-only logistic baseline: 11.43% external accuracy. At d=8, C linear AE MSE 0.030779 vs nonlinear AE 0.056153; original nonlinear advantage does not generalize consistently. External data strongly differs in intensity and scale. Primary results retained without modification; cropping/peak variants are explicitly post-hoc diagnostics, not a new held-out result or a tuned production solution. New domain adaptation requires fresh development and test sets.

Numerical audit: max reconstruction MSE discrepancy 1.076561530199971e-08; max classifier logit discrepancy 4.096350977977892e-06; 77 saved prediction records and 21 confusion matrices independently reconciled; 21 post-hoc sensitivity records. Implementation-level independence only. Quantization roundtrip uses historical codec, independent numerical reconstruction audit. Initial local MD5 constant had a transcription error, corrected against canonical workflow; reran full evaluation successfully without weakening checks.

## Artifacts and reproduction

Externally delivered AetherNeuralLab_Campaigns_ABCDE_ExternalQualified.zip, 15,192,532 bytes, SHA-256 18084bce7b5a4a1db7a8f0dc57e7877ffb41bd125eb391d810b2c865ed7ff28d. All 13 manifest entries verified; includes unchanged ABCDE ZIP, canonical acquisition ZIP, full results, provenance, sensitivity, prediction arrays, report and source.
Exact executed Git blobs verified by readback: evaluate.py ea4ceb6fb11731bcf9966f295b344ac23bbf21af; sensitivity.py e56ca5b855d973d9b5f1c89b1a65882beaf4994c. Summary JSON SHA-256 9ca57bc1522876d14600a44991788c3878d18570eb9a8b21e343085362c70ab3. Binary archive delivered externally, not hosted in this repository.

Extract ABCDE, nested ABCD and ABC into common ROOT, retaining original nested archive bytes. From this directory of executable scripts run python evaluate.py ROOT mnist-test-canonical.zip NEW_OUTPUT, then python sensitivity.py ROOT mnist-test-canonical.zip NEW_OUTPUT. CPU Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0, sklearn 1.8.0. No full CI or main merge. Next F1; preserve negative cross-domain transfer evidence and the B5 independent-acquisition limitation.
