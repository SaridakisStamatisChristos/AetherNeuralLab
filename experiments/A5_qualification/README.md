# A5 — Foundation qualification

Scope: local CPU scientific reproducibility of A1–A4, not external generalization or production qualification.

The independently implemented audit extracted unchanged ZIPs into a temporary directory, verified SHA-256 and CRC integrity, reconstructed splits, reloaded every neural checkpoint, refitted all classical models, reconstructed the five A4 corruption arrays using an independent displacement algorithm, and reran the original A1 source in a temporary directory.

Results: 58/58 neural checkpoint replays, 24/24 classical refits, 4/4 archive SHA-256 checks, 5/5 corruption hashes, 9 nested subsets, fresh A1 training with 349/360 correct, epoch 49, identical confusion matrix, maximum history difference 1.1920928955078125e-7. The four source Git blob hashes match the A4 branch tree. No binary archive was uploaded to GitHub. All original archives are included byte-for-byte in the externally delivered cumulative ZIP, along with `A5_qualification/audit.py` and full `audit_results.json`. Run `python A5_qualification/audit.py .` from the extracted cumulative archive using Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0 and threadpoolctl.

Limitations: one dataset reused across campaigns; no external generalization test; replay is not retraining except A1; no GPU/Windows/CI qualification. A2 split overlap and A3/A4 shared test samples prevent interpreting repeated scores as independent population replicates. A4 changes update counts with data budgets. No novelty or universal architecture ranking claim.

Next B1: matched MLP/CNN comparison crossed with translation augmentation, fixed parameter and training budgets where feasible, validation-only choices; exploratory legacy digits benchmark with separately sourced untouched external data reserved for confirmation. Report clean accuracy, shift accuracy, cross entropy, parameters, training and inference time, and clipping/cropping sensitivity. Do not select or tune using test labels.

## L0 source restoration
The exact archived audit.py is now in Git (98dcff9f1a8b3db9fa62cea9d988c93cd4dba641). It requires original A archives and includes fresh A1 training; it was not re-executed during L0. See ../../docs/REPRODUCTION.md.
