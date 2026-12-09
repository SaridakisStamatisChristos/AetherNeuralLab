# L0 qualification checkpoint

Parent K5: 41242b0aabf694c7d05b8686f4d47d38973e8bf6.
Verified repair/source/docs tree commit: f9b013dc0c158e9298eb4649dbfe21d1bd7d9d95.
Prospective L protocol commit: dabe0f5cb9561088b6017fbef24862836319ff7c (blob 50841d2ecb859bb16aeb9b45c6fdec2c766241c1).
Main observed 9467642fc50aa4aa4979991bc88e12b8d700c711; not modified.
No new neural training, no L1–L5 run, no main merge or final release.

| Gate | State |
|---|---|
| L0.1 | VERIFIED_SOURCE_AND_LOCAL_REPLAY |
| L0.2 | VERIFIED_LOCAL (online corpus acquisition untested) |
| L0.3 | PARTIAL_REMOTE_CI_UNRUN |
| L0.4 | VERIFIED |
| L0.5 | VERIFIED |
| L0.6 | PARTIAL_BINARY_UPLOAD_BLOCKED |
| L0.7 | PARTIAL_EXTERNAL_LOGS_MISSING |

See ../../docs/REVIEW_RESPONSE.md for each issue and corrections. B2 baseline passed; B5 36 original neural checkpoints, 3 TTA, 12 B4 checks, exact original per-run results and external summary, max loss delta 1.7881393432617188e-7. A5 original source also restored, not re-executed because it retrains A1. D/E split files exact; loaders 1077/360/360. F1 seven original sources recovered locally, all eight tokenizer files and dataset/provenance byte-identical; 32 metric records exact excluding timing. Online apt path untested. 21 remote Git object identities verified; five local Python sources parse; corrupt evidence and missing corpus negative checks passed. MNIST archived MD5/SHA-256 and gzip checks passed locally; remote workflow not rerun. Twelve F–K textual evidence files now hosted in Git. K’s original hypotheses failed; exploratory SMV advantage not novelty. E3 correction and overall simple-baseline pattern documented.

A–K original archive remains byte-identical, 29,940,553 bytes, SHA-256 5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d. New cumulative L0 remediation archive AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip, 30,018,402 bytes, SHA-256 ca8a4f131c73e09530e1965da53efbfd3aa00ec2d61dd7102cc06a2f3c76e6ff, 33/33 manifest entries verified; parent bytes preserved. Local REPORT.md SHA-256 5189ad7c1b0fec9fb23faaae2da95da0944069de1ee0bfc05d12af33a3960c17; EVIDENCE_LEDGER.json 383347c718ccf9ee678a14d24b34f2d4b1f6c5c2622440cae1ca297013786881. Binary archives not hosted on GitHub.

Operational blocker: no release-asset upload action in current GitHub connector, no local gh/network. Repository contains tools/evidence.py; verify/extract-b executed; publish/fetch not executed. Owner with authenticated gh can explicitly run python tools/evidence.py publish /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip for separate evidence-only prerelease and post-upload download/verification. Raw external reviewer logs and remote acquisition CI still outstanding. Do not treat L0 as unconditionally closed or commence L training without resolving or accepting outstanding prerequisites. Historical B2 zero-byte anomaly, B5 writer linkage, F external natural-language scope and institutional/vendor independence remain open.
