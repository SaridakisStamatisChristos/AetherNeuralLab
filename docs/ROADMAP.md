# Research programme

A — Foundational MLPs: A1 digits baseline (trained, checkpoint verified); A2 classical baselines and multi-seed comparisons; A3 capacity and regularization; A4 optimization and calibration; A5 qualification.
B — CNNs: image classification, inductive biases and robustness.
C — Autoencoders: compression, reconstruction and latent representations.
D — Recurrent networks: RNN, LSTM and GRU sequence learning.
E — Transformers: attention implementation, ablations and scaling.
F — Miniature language models: tokenizer, corpus, causal transformer, training, held-out perplexity and inference.
G — Graph neural networks.
H — Reinforcement learning.
I — Neuroevolution and architecture search.
J — Neural memory mechanisms.
K — Novel architectures and falsifiable hypotheses.
L — Comparative scientific qualification.

All campaigns after A1 are planned, not completed. CPU-first; optional CUDA; fixed data partitions; validation-based model selection; test isolation; multi-seed statistics; matched baselines; preserve negative results, raw logs, weights and environment metadata. Avoid repeatedly tuning against A1 test data; use new untouched evaluation or nested resampling for future comparisons. No expensive CI by default. Separate research branches for future campaigns.
