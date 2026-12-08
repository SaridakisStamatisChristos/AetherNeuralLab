# AetherNeuralLab

A reproducible, CPU-first computational research laboratory for neural networks trained from scratch. Separate from Project NEURA's emergent communication research.

## A1 — foundational MLP

| Metric | Historical result |
|---|---:|
| Test accuracy | 96.94% |
| Correct | 349/360 |
| Parameters | 17,226 |
| Epochs | 50 |
| Selected epoch | 49 |

Original checkpoint independently reloaded and evaluated: 349/360 correct. Single split, single seed; not a generalization or novelty claim.

## Reproduce

Python 3.11 or compatible. Install CPU PyTorch from its CPU wheel index, then the pinned dependencies.

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python experiments/A1_digits_mlp/train.py
```

Training generates local weights.pt and results.json; do not overwrite historical evidence. See [A1 historical summary](experiments/A1_digits_mlp/historical_summary.json), [archive provenance](docs/ARCHIVE.md), and [research roadmap](docs/ROADMAP.md). No binary archive is hosted yet.

Actual training, held-out evaluation, optional GPU, negative results, reproducible evidence, and no unsupported novelty claims.
