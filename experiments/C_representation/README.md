# Campaign C — research evidence and continuation

## Qualified scope

C1–C4 executed locally: 45 new neural models trained from scratch, 2,250 epochs, 10 classical configurations. Historical inherited totals: 139 neural models and 6,410 epochs. CPU, deterministic, seeds 17/29/43, historical split 1077/360/360, validation-only checkpoint selection. C5 local numerical qualification passed; full independent acquisition and separate provider attestation remain open. No historical retraining, no CI triggered intentionally, no merge.

Exact executed training source SHA-256: 8e58b18947500a8ac6054810f6ec0324c5c70abb2d2e52114f9b29aadc6a3a53.
Exact independent NumPy audit source SHA-256: 440bdaeca1b3fdd1e093d5e1edfb48004d300ed5a102e74567f366ce0ac37c65.
Git blobs verified: training 2ab4ce805376386165e8575fc6529b84d67d4637; audit 7192663478b389bc6152c5b13a7339817fb10825.

## Evidence

| Gate | State | Evidence |
| --- | --- | --- |
| C1 | VERIFIED_LOCAL | Matched latent dimensions; 18 neural models, PCA/DCT; all results preserved |
| C2 | VERIFIED_LOCAL | 12 more models, 5 dimensions total, four quantization widths and actual packed/zlib bitstreams; raw and model-inclusive ratios |
| C3 | VERIFIED_LOCAL | Six denoising AEs, clean/noise/shift/occlusion tests |
| C4 | VERIFIED_LOCAL | Nine VAEs, posterior-mean reconstruction, KL, active coordinates, prior samples and interpolation |
| C5 | PARTIAL | 45 independent NumPy weight replays, 2250 epochs checked, 10 baseline checks, 220 scalar stream decodes, 55 probe refits, 440 corruption checks; 100 previously unseen same-source rows, independent MNIST acquisition blocked by DNS |

Maximum independently recomputed MSE delta 1.4304980644475052e-8; KL delta 7.271580653167575e-7; probe tolerance one image, max difference one image. Independence is implementation-level, not a separate attested provider. No novelty or universal superiority claim.

## Key observations

At dimensions 2/4/8/16/32, PCA MSE 0.05355/0.03767/0.02369/0.01038/0.00228; nonlinear AE 0.03840/0.02337/0.01412/0.00754/0.00576. Linear AE did not beat PCA. At d=8, 8-bit nonlinear payload ratio 4.94x, including raw parameters 0.185x; lossy vs packed source, not a matched-distortion codec claim. At d=16 sigma 0.5 denoising MSE 0.03637 vs conventional 0.07295; clean reconstruction deteriorates. At beta .1 all eight VAE coordinates collapse by mean-variance threshold .01, KL 0.000096; at .001 eight active, KL 10.311352. Prior diversity proxies not validated perceptual metrics.

## Archive

Externally delivered AetherNeuralLab_Campaigns_ABC.zip, 10,947,473 bytes, SHA-256 715be5244758bc4cb2a2dcfd32ea99d310530864129b6f0bcb4b951dcb68e9ac. 568 manifest entries verified; original AB ZIP retained byte-for-byte, SHA-256 bba78bfd79d6f47a2d58256f000a2525f4338f73e88c716c5ebd01f48c9fecd9. Summary JSON SHA-256 6f4c77f0daea733b710d43fc045cb9b5b472d36e787971befdf88d2182427f01. Archive is downloadable from research conversation, not hosted in this repo. Full weights, histories, samples, streams, per-run results, logs, manifests, external acquisition attempt, detailed limitations and D–L roadmap included.

Extract the cumulative ZIP, then from its root run python -m zipfile -e AetherNeuralLab_Campaigns_AB.zip historical. From C directory use python run.py runs_reproduced C1 ../historical/B5_qualification/external_optdigits_base17.txt (repeat for C2, C3, C4). Audit existing results with python audit.py runs ../historical/B5_qualification/external_optdigits_base17.txt ../AetherNeuralLab_Campaigns_AB.zip audit_replayed.json. Dependencies observed Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, sklearn 1.8.0, scipy 1.17.0, threadpoolctl. The VAE validation criterion is deterministic posterior mean reconstruction plus KL, not Monte Carlo ELBO. No Windows/CUDA qualification.

Next: recover verified C branch and ABC ZIP; preserve outstanding independent acquisition gate; proceed D1 in a new branch as resources allow.
