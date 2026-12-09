# Reproduction guide (L0)

Use a fresh clone/output directory on the L0 branch; do not overwrite historical archives. Python 3.13.5 Linux CPU was the reference environment for later campaigns; earlier environment versions are in campaign records. Install torch 2.10.0 from the CPU wheel index and root requirements. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Version drift may change exact results; preserve raw logs and per-seed outcomes. Do not use Python -O for assertion-based historical audits.

- A1–A4/B1/B3: follow their existing run.py and README commands.
- A5: recovered audit.py expects original four A ZIPs. It includes a fresh A1 run; use separate extraction directory.
- B2: use `python tools/evidence.py extract-b ARCHIVE.zip B-archives` (ARCHIVE.zip means the exact A–K archive, verified by digest). From B2 directory, `python run.py /absolute/path/B-archives/AetherNeuralLab_B1.zip baseline`, then zeros_0, zeros_1, circular_0, circular_1, summary modes for full training. Baseline replay locally verified in L0.
- B4 depends on B3 original checkpoints. B5: `python experiments/B5_qualification/audit.py B-archives experiments/B5_qualification/external_optdigits_base17.txt replayed_results.json`. B5 depends on original B1–B4 ZIPs and checks exact hashes; freshly repacked training results are not substitutes.
- C: run.py/audit.py per report; historic audit may require archive evidence.
- D/E: original split.json now present. `python run.py D1` or `python run.py E1` from corresponding directory. Audit prerequisites include historical metrics, logistic baseline and checkpoints. D/E digit loaders checked without retraining.
- F: from experiments/F_language, run `python acquire_corpus.py` with historical Debian ConTeXt and GPL-2 files installed, or `python acquire_corpus.py --download` on configured Debian bookworm apt. Package candidate 2021.03.05.20230120+dfsg-1+deb12u1 per https://packages.debian.org/bookworm/context; actual bytes checked against original SHA-256, fail closed on version/license mismatch. --root can point to an extracted package tree. Local recovery tested; online download not tested. See archive for complete original corpus and license notices, retained unchanged. Then run f1.py (tokenizers), f2.py, f4.py, f5.py and f5_token_audit.py per F checkpoint.
- G: original graphlab.py data/G1/G2/G3 and qualify.py; preserve initial run, create strict/ by copying graphlab.py and qualify.py byte-identically then run repair.py in parent and G1/G2/G3 + qualify.py in strict. Run baseline_repair.py and fresh_challenge.py in parent. Only corrected baseline JSON is authoritative.
- H–K: follow each CHECKPOINT.md's exact ordered commands; do not conflate deterministic rerun with independent data/provider validation.
- L: [frozen protocol](../experiments/L_qualification/PROTOCOL.md), not yet executed.

The archive and repository have different roles. See ARCHIVE.md for exact immutable binary identity and publication status. Reproduction from source can reproduce experiments but exact historical checkpoint audits require original weights and ZIP bytes.
