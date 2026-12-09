# AetherNeuralLab

A CPU-first computational research laboratory for neural networks trained from scratch, separate from Project NEURA. Campaigns A–K have executed controlled experiments, with positive and negative results retained. Campaign L final qualification has not started. L0 addresses an externally reported reproduction review.

## Scientific headline

Across these small controlled tasks, increased neural architectural complexity frequently failed to outperform simpler statistical or exact algorithmic baselines; high in-distribution performance repeatedly failed to establish structural understanding or robust generalization. This is a scoped empirical pattern, not a universal conclusion about neural networks.

| Campaign | Research focus | Main evidence |
|---|---|---|
| A | MLP and classical baselines | [A2](experiments/A2_baselines/README.md), [A5](experiments/A5_qualification/README.md) |
| B | Convolution, spatial robustness | [B2](experiments/B2_spatial/README.md), [B5](experiments/B5_qualification/README.md) |
| C | Representation learning | [Report](experiments/C_representation/README.md) |
| D | Recurrence | [Report](experiments/D_recurrence/README.md) |
| E | Attention | [Report](experiments/E_attention/README.md) |
| F | Miniature language models | [Report](experiments/F_language/REPORT.md), [Ledger](docs/evidence/F/EVIDENCE_LEDGER.json) |
| G | Graph learning | [Report](docs/evidence/G/REPORT.md), [Ledger](docs/evidence/G/EVIDENCE_LEDGER.json) |
| H | Reinforcement learning | [Report](docs/evidence/H/REPORT.md), [Ledger](docs/evidence/H/EVIDENCE_LEDGER.json) |
| I | Neuroevolution | [Report](docs/evidence/I/REPORT.md), [Ledger](docs/evidence/I/EVIDENCE_LEDGER.json) |
| J | Neural memory | [Report](docs/evidence/J/REPORT.md), [Ledger](docs/evidence/J/EVIDENCE_LEDGER.json) |
| K | Experimental SMV architecture | [Report](docs/evidence/K/REPORT.md), [Ledger](docs/evidence/K/EVIDENCE_LEDGER.json) |
| L | Final qualification | [Prospective protocol](experiments/L_qualification/PROTOCOL.md) |

## Reproduce

See [reproduction manual](docs/REPRODUCTION.md), [archive provenance and availability](docs/ARCHIVE.md), [review response](docs/REVIEW_RESPONSE.md), and [roadmap](docs/ROADMAP.md). Use a fresh environment and output directory, CPU PyTorch 2.10.0 and pinned packages. Some historical qualification audits require the immutable binary archive, not just repository source; both archives are now publicly downloadable, with the L0 tag discrepancy documented in the archive guide. The report files and evidence ledgers F–K are now tracked in Git.

Historical A1: 349/360 correct, 96.94% accuracy, 17,226 parameters, 50 epochs, selected epoch 49. Single split and seed; not a superiority claim.

677 primary training runs and 42,385 recorded primary epochs are historical activity counts, not a measure of scientific significance. K's three prespecified hypotheses failed; exploratory SMV p=1 results do not establish novelty. External reproduction results are reviewer-reported, pending raw logs. No final release or main merge.
