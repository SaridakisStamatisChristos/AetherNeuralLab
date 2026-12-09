# AetherNeuralLab — Campaign K: evidence-driven architecture investigation

## Executive result
K1–K5 executed within a local controlled experimental scope. Forty independently trained configurations (five paired seeds across eight variants), 720 primary epochs, 8,640 optimizer updates, 552,960 training example presentations, 682 nominal parameters each. Four selected full reproductions add 72 epochs and are excluded from primary counts. All three prespecified superiority hypotheses for squared suffix-max veto (SMV) failed. Exponent-one SMV produced an exploratory advantage under repeated distractors, with important counterexamples. No novel theorem priority or general architecture superiority claimed.

## K1: protocol and provenance
See PROTOCOL.md for the locally frozen pre-training hypotheses, candidate bank and initial prior art; its hash was recorded before training. This was not a public third-party preregistration. The prior J5 commit and A–J archive were recovered and verified. Recursive inventory reconciled 1,593 entries from recognized top-level string-to-SHA manifests, with the historical zero-byte B2 nested ZIP anomaly retained; this is not a claim that every older manifest format was requalified. Earlier findings motivating candidates: G structural symmetry, H policy relocation, I shortcut failure, J order ambiguity, F extrapolation limitations. Selected temporal retrieval mechanism; other candidate directions deferred, not experimentally qualified in K. See NOVELTY.md for additional mechanism-level review. Literature review based on retrieved abstracts/records; no independent human review or exhaustive search.

## K2–K3: implementation and matched experiment
All architectures share one key projection, value projection, linear decoder and two scalar parameters; content threshold cancels in softmax and is effectively inactive. Seed-specific initializations and minibatch permutations are paired. Each trains 18 epochs, 768 episodes, 12 writes, batch 64, Adam lr 0.003, gradient clipping 2, checkpoint minimum validation NLL on 192 disjoint episodes. All train on same noisy-query, conflicting-write examples. Nominal parameter and update budgets matched, not actual FLOPs or wall time. Data generated separately per split; training API only calls train/val during fitting, though files physically coexist. Eight values are random, target latest exact query-key write. Distractors include one- and two-bit neighbors. All 3,648 primary episodes exact-input disjoint; distinct episode identity is not structural isomorphism disjointness. No natural-language/empirical dataset.

### Frozen model accuracy (five-seed mean)
| Mode | test | long32 | long128 | weak128 | noise32 | near32 | unique128 | fresh96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| content | 37.60% | 41.30% | 37.71% | 41.09% | 34.38% | 39.38% | 100.00% | 50.83% |
| recency | 94.32% | 72.19% | 32.34% | 32.66% | 62.29% | 49.32% | 22.14% | 14.32% |
| stick | 94.69% | 93.49% | 85.52% | 74.06% | 79.06% | 59.06% | 86.67% | 74.74% |
| stick_raw | 94.69% | 93.49% | 85.52% | 74.06% | 76.93% | 59.06% | 86.67% | 74.74% |
| gate | 36.61% | 40.26% | 37.24% | 35.52% | 36.93% | 32.71% | 92.08% | 44.69% |
| max1 | 94.53% | 93.28% | 85.57% | 76.82% | 76.30% | 59.53% | 87.08% | 85.52% |
| max2 | 92.97% | 90.68% | 80.10% | 62.81% | 78.59% | 54.53% | 79.79% | 82.97% |
| delta | 83.59% | 63.96% | 32.76% | 26.56% | 54.17% | 36.30% | 22.29% | 44.69% |
| Exact raw nearest/latest | 100.00% | 100.00% | 100.00% | 100.00% | 96.88% | 100.00% | 100.00% | 100.00% |

Exact lookup is the algorithmic oracle on clean episodes. No neural read beats it. Noisy-query nearest is a diagnostic not exact latent-key oracle.

## K4: prespecified hypotheses and falsification
- H1: **FAIL**; paired candidate-minus-control mean -5.417 percentage points, descriptive five-seed bootstrap interval [-7.396, -3.646]. Differences: [-0.09114583333333326, -0.0625, -0.04166666666666663, -0.04947916666666663, -0.02604166666666663].
- H2: **FAIL**; paired candidate-minus-control mean -11.250 percentage points, descriptive five-seed bootstrap interval [-14.479, -8.125]. Differences: [-0.17447916666666674, -0.11197916666666663, -0.08854166666666663, -0.06510416666666674, -0.12239583333333326].
- H3: **FAIL**; paired candidate-minus-control mean -14.010 percentage points, descriptive five-seed bootstrap interval [-17.969, -11.354]. Differences: [-0.21614583333333337, -0.11979166666666663, -0.13541666666666663, -0.10416666666666674, -0.125].

H1 also failed absolute 90% long128 and 95% short thresholds. H2 required +5 points weak128; H3 required +2 points over exponent one. No threshold retroactively changed.

Fresh96 separately authored generator: 384 examples; identical two-bit-neighbor suffix after true write. Exponent-one vs normalized stick-breaking paired mean +10.78125 pp; all five differences positive, descriptive seed bootstrap [8.8542, 12.7604] pp. Not confirmatory; both mechanism and task were designed by same assistant, no independent research team.

Post-hoc paired multiplicity stress: 256 base prefixes, two suffix-value regimes, 0/8/32/128/256 added writes; 400 NumPy model-condition evaluations. Prefixes paired, 0 condition duplicated across regimes. No model selection or tuning.

| Distractors | SMV1 random | Stick random | SMV1 coherent wrong | Stick coherent wrong |
|---:|---:|---:|---:|---:|
| 0 | 99.61% | 99.53% | 99.61% | 99.53% |
| 8 | 92.73% | 86.33% | 80.94% | 77.89% |
| 32 | 90.55% | 78.91% | 69.38% | 66.17% |
| 128 | 82.89% | 69.30% | 57.34% | 52.58% |
| 256 | 80.86% | 66.25% | 49.77% | 45.16% |

The advantage is confined to some distractor regimes. Coherent incorrect values can overwhelm both mechanisms. See THEOREMS.md for exact binary-gate proof, idempotent raw veto, and counterexample to normalized robustness. The max/product algebra is known in fuzzy logic. No formal verification.

## K5: verification
40/40 finite checkpoints; 360 independent NumPy/SciPy vs PyTorch model-split comparisons, 130,560 individual predictions, zero prediction disagreements, max logit discrepancy 1.9344143e-05, max NLL discrepancy 1.40242464e-06. All saved validation selection indices and weights/source/train-val data hashes checked. 3,648 primary episodes independently audited; 384 fresh episodes verified by independent exact lookup and uniqueness check. 16,356 binary gate test cases. Four selected full reproductions (stick, max1, max2, delta, seed 17) reproduce byte-identical weights and training histories. Same-host numerical implementation is not provider/institution independence.

Timing: batch-32, CPU, 3 warmups/9 measurements; raw samples stored. No claim of speed superiority. SMV and stick materialize sequence projections; no peak memory measurement.

## Reproduction
Linux CPU Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Run `python k.py data`, `python k.py train`, `python audit.py`, `python reproduce.py`, `python stress.py`. Primary training does not select on held-out splits. Completed runs check source, train/validation data, config and weight identity; incomplete runs restart, not optimizer resume. Raw artifacts and negative results preserved.

## Gate dispositions
K1: locally verified candidate bank, documented initial review and frozen protocol; external novelty unverified. K2: implemented two candidate exponents and six controls, source identity checked. K3: executed 40 parameter/update-matched runs; exact cost matching not done. K4: falsified all three hypotheses and documented diagnostic wins and counterexamples. K5: local numerical audit/reproduction and archive verification; independent institutional replication, full automated vendor assurance, broad novelty, native Windows/CUDA qualification and empirical benchmarks remain open. No main merge, CI run or release. Next L1 historical integrity and final scientific consolidation.

