---
license: apache-2.0
base_model: answerdotai/ModernBERT-base
library_name: transformers
pipeline_tag: text-classification
tags:
  - security
  - secret-detection
  - modernbert
datasets:
  - Samsung/CredData
---

# leakwise-modernbert

Classifies whether a line of code contains a real credential. Used by
[leakwise](https://github.com/Eh290/leakwise), which picks candidate lines and passes them to this model.

## Results

Held-out test set: 108 repositories not used in training, 3,060 labelled secrets. Each secret counts once; 95% intervals from 2,000 repository-level bootstrap resamples.

| Scanner | Precision | Recall | F1 (95% CI) | Time |
|---|---|---|---|---|
| leakwise (PyTorch, T600 GPU) | 0.850 | 0.855 | **0.853** (0.79-0.90) | 1868 s |
| leakwise (ONNX int8, CPU) | 0.892 | 0.767 | **0.825** (0.77-0.88) | 3899 s |
| detect-secrets 1.5.0 | 0.457 | 0.402 | **0.428** (0.35-0.52) | 54 s |
| gitleaks 8.30.1 | 0.855 | 0.269 | **0.409** (0.31-0.51) | 9 s |
| CredSweeper 1.20.2 (trained on CredData) | 0.993 | 0.985 | **0.989** (0.98-0.99) | 169 s |

Per-line F1 (CredData's rule, every line of a key block counts): leakwise (PyTorch, T600 GPU) 0.835, leakwise (ONNX int8, CPU) 0.809, detect-secrets 1.5.0 0.351, gitleaks 8.30.1 0.635, CredSweeper 1.20.2 (trained on CredData) 0.974.

CredSweeper's ML model was trained on CredData including the test repositories, so its row is not held-out.

## Input

```
file: <extension> <src|test|doc>
<previous line>
>> <line under review>
<next line>
```

Build it with `leakwise.features.make_text`. Label 1 = secret; the threshold is in `leakwise.json`.

## Training

CredData (Apache-2.0, values already replaced with fakes by CredData), split by repository 70/10/20.
1 epoch, batch 16, lr 3e-5, max 128 tokens, fp32, one 8 GB GPU, about 1.5 h.

## Files

- `model.safetensors` + tokenizer: PyTorch model
- `onnx/model.int8.onnx`: int8 CPU model (lower recall, see table)
- `quick.npz`: linear pre-filter
- `leakwise.json`: thresholds and settings

## Limits

Open-source code only. Misses about 15% of secrets; about 15% of findings are false alarms. Use alongside
provider-side secret scanning.
