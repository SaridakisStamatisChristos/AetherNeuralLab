# Evidence provenance and availability

Historical A1 archive nn_lab.zip SHA-256 2fdb8b61939466fa7e503e3a23d0b5adb34d77b5aac5bcc80f16b11235d6b031. Original state dictionary reproduced 349/360 correct. Retained unchanged within later cumulative archives.

Current immutable A–K archive: **AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip**, 29,940,553 bytes, SHA-256 5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d. K5 commit 41242b0aabf694c7d05b8686f4d47d38973e8bf6. 121 top-level manifest entries verified; previous archives nested unchanged. Known B2 zero-byte self-named nested ZIP retained as historical anomaly; valid parent B2 ZIP is present.

**Storage status:** F–K reports and ledgers are tracked in Git, with exact archived Git blob identities. Full ZIP remains an external downloadable artifact. No binary release asset yet exists. It must not be described as repository-hosted.

The explicitly invoked `tools/evidence.py publish /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip` command requires authenticated GitHub CLI access. It creates a separate evidence-only prerelease tag evidence-a-k-v1 pointing to K5, then downloads and verifies the asset. It does not merge main or publish a final scientific release. Do not overwrite or delete existing assets. Run the command only with the repository owner's authority. Local verify/extract-b operations were tested; remote publish/fetch were not executed here. On a future published release, `python tools/evidence.py fetch /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip` checks the tag and exact bytes.

To verify locally: `python tools/evidence.py verify /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip`. To extract exact B1–B4 historical inputs: `python tools/evidence.py extract-b /path/to/AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip /path/to/B-archives`. No silent archive rewriting.
