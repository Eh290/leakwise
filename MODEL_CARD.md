---
license: apache-2.0
base_model:
  - answerdotai/ModernBERT-base
  - jhu-clsp/ettin-encoder-32m
library_name: transformers
pipeline_tag: text-classification
tags:
  - security
  - secret-detection
  - modernbert
datasets:
  - Samsung/CredData
---

# leakwise models

Classify whether a line of code contains a real credential. Used by
[leakwise](https://github.com/Eh290/leakwise), which picks candidate lines and passes them to these models.

- `fast/`: Ettin-32M, distilled from the accurate model; int8 ONNX for CPU. Default.
- root: ModernBERT-base fine-tune (PyTorch). Used with `--accurate`.

## Results

Held-out test set: 108 repositories not used in training, 3,060 labelled secrets. Each secret counts once; 95% intervals from 2,000 repository-level bootstrap resamples.

| Scanner | Precision | Recall | F1 (95% CI) | Time |
|---|---|---|---|---|
| leakwise accurate (ModernBERT, T600 GPU) | 0.846 | 0.831 | **0.838** (0.79-0.88) | 1214 s |
| leakwise fast (32M model, CPU) | 0.795 | 0.821 | **0.808** (0.75-0.86) | 190 s |
| detect-secrets 1.5.0 | 0.457 | 0.402 | **0.428** (0.35-0.52) | 54 s |
| gitleaks 8.30.1 | 0.855 | 0.269 | **0.409** (0.31-0.51) | 9 s |
| CredSweeper 1.20.2 (trained on CredData) | 0.993 | 0.985 | **0.989** (0.98-0.99) | 169 s |

Per-line F1 (CredData's rule, every line of a key block counts): leakwise accurate (ModernBERT, T600 GPU) 0.827, leakwise fast (32M model, CPU) 0.841, detect-secrets 1.5.0 0.351, gitleaks 8.30.1 0.635, CredSweeper 1.20.2 (trained on CredData) 0.974.

CredSweeper's ML model was trained on CredData including the test repositories, so its row is not held-out.

## Training

- Data: CredData (Apache-2.0; credential values already replaced with fakes by CredData), split by repository
  70/10/20.
- Accurate: ModernBERT-base, 1 epoch, batch 16, lr 3e-5, 128 tokens, fp32, one 8 GB GPU, about 1.5 h.
- Fast: Ettin-32M, 2 epochs on 467K lines with half hard labels and half the accurate model's scores, 64 tokens.
- Each folder's `leakwise.json` holds the thresholds, all chosen on the validation repositories.

## Limits

Open-source code only. Misses about 15-20% of secrets; about 15-20% of findings are false alarms. Use alongside
provider-side secret scanning.
