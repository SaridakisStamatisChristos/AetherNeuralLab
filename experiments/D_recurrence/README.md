# Campaign D — recurrence and sequence learning

Parent: e5b03a9a08de63a68b52c5694483281b2caefedb. The parent A–C archive's SHA-256 matched 715be5244758bc4cb2a2dcfd32ea99d310530864129b6f0bcb4b951dcb68e9ac; all 568 manifest entries and ZIP CRC verified. No prior training repeated.

| Gate | State | Evidence |
| --- | --- | --- |
| D1 | VERIFIED_LOCAL | 12 trained networks, 24 epochs each, 3 seeds, approximately matched parameter budgets, historical digits split, train-only logistic baseline |
| D2 | VERIFIED_LOCAL | 54 models, 3 tasks, 2 train lengths, 3 families, 3 seeds, 18 epochs; held-out 48/96 sequence lengths, analytic oracle and constant finite-memory control |
| D3 | VERIFIED_LOCAL | 24 RNN/GRU runs, 16 epochs, full/truncated BPTT, clipped/unclipped gradients, gradient quantiles and input gradients |
| D4 | VERIFIED_LOCAL | 9 models, 20 epochs; disjoint generated grammar documents, train-only n-grams, analytic entropy, greedy free-running validity |
| D5 | PARTIAL | 99 NumPy checkpoint replays, 165 extrapolation/generation replays, 24 gradient-record checks, 7 synthetic split checks, disjoint documents, independent acquisition blocked by DNS |

Maximum loss discrepancy: 1.9957630570388574e-7. Historical 100-image writer-disjoint digit sample evaluated; not independently acquired. MNIST retrieval failed. No institutional or provider independence attested. Gradient records checked for finite values and exact truncation-boundary zeros, not independently differentiated. No padding (fixed-length batches). No divergence observed at chosen learning rate. No Windows/CUDA qualification, no broad architecture superiority, no novelty claim. Timing from concurrent workers is indicative only.

D1 held-out mean accuracy: MLP 96.39%, logistic 95.83%, RNN 93.89%, GRU 92.22%, LSTM 89.54%. D2 12-step copy: RNN 95.46%, LSTM 83.14%, GRU 85.55%; 24 steps: 78.34%, 48.55%, 48.24%. D2 12-step GRU adding MSE 0.01737; at 96 steps 0.35630. D3 all 48-step adding configurations near constant MSE 0.17810 despite larger GRU early gradients. D4 mean GRU perplexity 3.4384, final-mode accuracy 87.33%, free-running valid 84.72%; bigram perplexity 4.2113. Synthetic grammar with fixed positions, not natural language.

Totals: 99 new models, 1,824 new epochs; 238 cumulative, 8,234 cumulative. Seeds 17/29/43; minimum validation loss selection. C5 and D5 partial. No historical qualification overstated. No merge.

## Archive and reproducibility

Externally delivered AetherNeuralLab_Campaigns_ABCD.zip: 11,897,546 bytes; SHA-256 547abffc1db736ceec6a20abf5c1e464eed1c96b5530ca96bfdab3417284f039; 227 manifest entries verified; original ABC archive unchanged. Full weights, histories, split, source, logs, baseline weights and independent audit are included. Binary archive is not hosted in this repository.

Executed run.py SHA-256 16e61cd53993d4fc55fbb9bf4e78843191de34884c31e4a4e379728b36980d1f (Git blob 95d467f86ad3c76faea667b87c0e7a003506d937).
Executed audit.py SHA-256 c5225e7b7ce4e9f0e892df2a20b7ce51497c67526cd1618f8ce6d682f45819e1 (Git blob ca58b38e9a7f373faa537ea50e69819c3fe5bf79).
Both Git blobs read back and matched local Git object identities exactly.

Extract the cumulative ZIP and enter D. Install CPU torch and numpy/scipy/scikit-learn/threadpoolctl, versions recorded in environment.json. Run python run.py D1 (repeat D2/D3/D4), optionally partition by worker arguments i n. Completed run pairs checked by digest and skipped. Run python audit.py to replay archived checkpoints; logistic.json and split.json are included in the archive. To reproduce from repository alone, first supply split.json from archive and fit LogisticRegression(C=1,max_iter=1500) on flattened run.digits() training rows; save logistic.json with accuracy, log_loss and parameter count before audit. Use separate clean output directory for fresh training.

Next: E1 attention, with independent acquisition gates C5/D5 open. Work in a new branch from this checkpoint.

## L0 input restoration
Historical split.json is now tracked (05a1e107a121eefa09a4e203a279fe291374a35e); D1 digits() loaded 1077/360/360 examples locally without training. This supersedes the requirement to extract split.json from an external archive. Historical audit still requires archived checkpoint evidence.
