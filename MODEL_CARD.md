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

- `fast/`: first 6 layers of Ettin-32M (27M parameters), int8 ONNX for CPU, plus the linear pre-filter
  (`quick.npz`). Default. Updated in 0.4.0.
- root: ModernBERT-base fine-tune (PyTorch). Used with `--accurate`. Unchanged since 0.2.0.

Each release is tagged (`v0.2.0`, `v0.3.0`, `v0.4.0`); leakwise downloads the files of its own version.

## Results (0.4.0 fast)

F1 on three held-out test sets (95% bootstrap intervals), with everything the model saw in training or validation
removed; whole scans on 8 CPU cores:

| Scanner | CredData | Issue reports | Issue reports, wild |
|---|---|---|---|
| **leakwise 0.4.0 fast** | **0.778** (0.73-0.83), 105 s | **0.871** (0.85-0.89), 38 s | **0.657** (0.51-0.77), 8 s |
| CredSweeper 1.20.2, ML retrained on CredData training repos | 0.965, 169 s | 0.503, 86 s | 0.077, 16 s |
| Betterleaks 1.10.1 | 0.615, 3 s | 0.692, 7 s | 0.630, 2 s |
| gitleaks 8.30.1 | 0.409, 7 s | 0.741, 8 s | 0.604, 3 s |
| detect-secrets 1.5.0 | 0.435, 77 s | 0.368, 27 s | 0.167, 6 s |

The wild set has only 25 real secrets: leakwise, Betterleaks and gitleaks are tied there.

Test sets: 108 CredData repositories (3,035 secrets, per secret); issue-report test split (4,791 issues, 656
secrets) and wild split (1,334 issues, 25 secrets) of https://zenodo.org/records/17430336, per candidate. Full table:
https://github.com/Eh290/leakwise

## Training

- Data: CredData (Apache-2.0, split by repository 70/10/20) and the issue-report dataset's training split
  (CC BY 4.0). Validation and test splits were never trained on.
- Accurate: ModernBERT-base, 1 epoch, batch 16, lr 3e-5, 128 tokens.
- Fast: first 6 of Ettin-32M's 10 layers, 3 epochs on 500K lines, targets 30% hard label and 70% the accurate
  model's score, 64 tokens. Pre-filter: hashed character n-grams and words with logistic regression.
- `leakwise.json` has separate thresholds for code and for prose files (Markdown, text).
- `leakwise.json` holds the thresholds, chosen on the validation sets only.

## Limits

Misses about 15-25% of secrets. In text with very few real secrets, more than half of the findings can be false
alarms (often UUIDs and hashes). Use alongside provider-side secret scanning.
