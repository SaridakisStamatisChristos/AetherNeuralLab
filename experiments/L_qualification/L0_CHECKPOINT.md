# L0 qualification checkpoint

Parent K5: 41242b0aabf694c7d05b8686f4d47d38973e8bf6.
Verified repair/source/docs tree commit: f9b013dc0c158e9298eb4649dbfe21d1bd7d9d95.
Prospective L protocol commit: dabe0f5cb9561088b6017fbef24862836319ff7c (blob 50841d2ecb859bb16aeb9b45c6fdec2c766241c1).
Main observed 9467642fc50aa4aa4979991bc88e12b8d700c711; not modified.
No new neural training, no L1–L5 run, no main merge or final release.

| Gate | State |
|---|---|
| L0.1 | VERIFIED_SOURCE_AND_LOCAL_REPLAY |
| L0.2 | VERIFIED_LOCAL (online apt unresolved) |
| L0.3 | VERIFIED_REMOTE_CI_AND_ARTIFACT |
| L0.4 | VERIFIED |
| L0.5 | VERIFIED |
| L0.6 | VERIFIED (standalone provenance tag; original release hosts the asset) |
| L0.7 | PARTIAL_EXTERNAL_LOGS_MISSING |

See ../../docs/REVIEW_RESPONSE.md for each issue and corrections. B2 baseline passed; B5 36 original neural checkpoints, 3 TTA, 12 B4 checks, exact original per-run results and external summary, max loss delta 1.7881393432617188e-7. A5 original source also restored, not re-executed because it retrains A1. D/E split files exact; loaders 1077/360/360. F1 seven original sources recovered locally, all eight tokenizer files and dataset/provenance byte-identical; 32 metric records exact excluding timing. The L0 closure attempt failed because the execution environment could not resolve the context and base-files packages in apt. All seven archived F1 inputs matched the repository checksum pins. 21 remote Git object identities verified; five local Python sources parse; corrupt evidence and missing corpus negative checks passed. MNIST archived MD5/SHA-256 and gzip checks passed locally; remote results appear below. Twelve F–K textual evidence files now hosted in Git. K’s original hypotheses failed; exploratory SMV advantage not novelty. E3 correction and overall simple-baseline pattern documented.

Both assets are publicly downloadable evidence-only prereleases. Unauthenticated downloads matched the original bytes, ZIP integrity checks and all 121 A–K and 33 L0 manifest entries. The recursive audit checked 22 distinct nonempty ZIPs, 12 flat SHA-256 manifests and B1–B4 historical identities; it preserved the known empty B2 entry.

| Asset | Bytes | SHA-256 | Observed tag target |
|---|---:|---|---|
| [AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/releases/download/evidence-a-k-v1/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip) | 29,940,553 | `5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d` | `41242b0aabf694c7d05b8686f4d47d38973e8bf6` |
| [AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/releases/download/evidence-l0-v1/AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip) | 30,018,402 | `ca8a4f131c73e09530e1965da53efbfd3aa00ec2d61dd7102cc06a2f3c76e6ff` | `9467642fc50aa4aa4979991bc88e12b8d700c711` (incorrect; expected `b4d9558d58f9a6a3988f7106e026bff82a0fcfb6`) |

GitHub assigned the L0 tag to main during publication despite the L0 branch selected in the form. The archive content and embedded A–K identity pass; the original release tag mismatch is documented below. Both assets are designated immutable research evidence by project policy. GitHub reports its repository-level release immutability flag as disabled.

[Scoped GitHub Actions run 48316901717](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/actions/runs/48316901717) passed on commit `bb4c37e00e647c1d2222670d54adc4503ba00305`. The branch was added to the existing path-filtered acquisition trigger. Logs showed both canonical files passing MD5 and SHA-256, with successful gzip validation under fail-fast execution. Downloaded [artifact 16291349734](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/actions/runs/48316901717/artifacts/16291349734) matched SHA-256 `2add049d131c7af94fd17056fcd7c1cc507b5b39f90a3d84adcf98643df891d6`. The two gzip files, both canonical manifests and SHA256SUMS were present. Local rechecks passed both manifests and gzip integrity. Artifact retention is seven days. GitHub reported that upload-artifact v4 was forced to Node.js 24 because it targets deprecated Node.js 20; the artifact uploaded successfully.

Claude raw logs remain open.

On 2026-12-09, the authorized correction from `9467642fc50aa4aa4979991bc88e12b8d700c711` to `b4d9558d58f9a6a3988f7106e026bff82a0fcfb6` was attempted. GitHub rejected the [leased Git push](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/actions/runs/48318450490) because the integration lacks workflow write permission. The [GitHub refs API update](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/actions/runs/48318646558) returned HTTP 403. A subsequent refs API read confirmed the original target. Release ID `475260647`, asset ID `855588660`, and the download URL matched their pre-attempt values. A fresh public download passed the pinned SHA-256 check.

Claude’s report supplies attributed external corroboration. Historical B2 zero-byte entry, B5 writer linkage, F external natural-language scope, independent institutional replication and novelty remain unresolved.

The proposed corrected provenance tag `evidence-l0-v2` targets `b4d9558d58f9a6a3988f7106e026bff82a0fcfb6`. The [standalone creation attempt](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/actions/runs/48320849075) returned HTTP 403, and the refs API returned HTTP 404 for the proposed tag afterward. The tag was subsequently created and verified as recorded below.

## Corrected L0 provenance

On 2026-12-09 the GitHub refs API returned HTTP 200 for `refs/tags/evidence-l0-v2` and resolved it directly to commit `b4d9558d58f9a6a3988f7106e026bff82a0fcfb6`. This standalone tag is the corrected provenance reference. The existing `evidence-l0-v1` release remains the download location, with release ID `475260647`, asset ID `855588660`, and the previously verified SHA-256 shown above. The original release tag still points to `9467642fc50aa4aa4979991bc88e12b8d700c711`. L0.6 is verified using the standalone provenance tag and the existing verified asset.
