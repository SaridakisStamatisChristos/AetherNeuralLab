# Evidence provenance and availability

Historical A1 archive nn_lab.zip SHA-256 2fdb8b61939466fa7e503e3a23d0b5adb34d77b5aac5bcc80f16b11235d6b031. Original state dictionary reproduced 349/360 correct. Retained unchanged within later cumulative archives.

Current immutable A–K archive: **AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip**, 29,940,553 bytes, SHA-256 5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d. K5 commit 41242b0aabf694c7d05b8686f4d47d38973e8bf6. 121 top-level manifest entries verified; previous archives nested unchanged. Known B2 zero-byte self-named nested ZIP retained as historical anomaly; valid parent B2 ZIP is present.

Both assets are publicly downloadable evidence-only prereleases. Unauthenticated downloads matched the original bytes, ZIP integrity checks and all 121 A–K and 33 L0 manifest entries. The recursive audit checked 22 distinct nonempty ZIPs, 12 flat SHA-256 manifests and B1–B4 historical identities; it preserved the known empty B2 entry.

| Asset | Bytes | SHA-256 | Observed tag target |
|---|---:|---|---|
| [AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/releases/download/evidence-a-k-v1/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip) | 29,940,553 | `5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d` | `41242b0aabf694c7d05b8686f4d47d38973e8bf6` |
| [AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip](https://github.com/SaridakisStamatisChristos/AetherNeuralLab/releases/download/evidence-l0-v1/AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip) | 30,018,402 | `ca8a4f131c73e09530e1965da53efbfd3aa00ec2d61dd7102cc06a2f3c76e6ff` | `9467642fc50aa4aa4979991bc88e12b8d700c711` (incorrect; expected `b4d9558d58f9a6a3988f7106e026bff82a0fcfb6`) |

GitHub assigned the L0 tag to main during publication despite the L0 branch selected in the form. The archive content and embedded A–K identity pass; L0 tag provenance remains open. Both assets are designated immutable research evidence by project policy. GitHub reports its repository-level release immutability flag as disabled.

To verify locally: `python tools/evidence.py verify /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip`. To extract exact B1–B4 historical inputs: `python tools/evidence.py extract-b /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip /path/to/B-archives`. No silent archive rewriting.
