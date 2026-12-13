# leakwise

Finds leaked credentials in code with small transformer models, and tells real secrets apart from placeholders,
test values and variable names.

1. A filter picks candidate lines: known key formats, PEM headers, high-entropy strings, and key-like names
   with a value assigned.
2. A linear model keeps the most suspicious ~3% of the rest. Lines in a known key format always go on.
3. A transformer judges each remaining line with its file type and neighbours. Multi-line keys (PEM, PuTTY,
   JWK) are reported as one block.

Two modes:

- **fast** (default): a 32M-parameter model ([Ettin](https://huggingface.co/jhu-clsp/ettin-encoder-32m)),
  int8 ONNX on CPU, no PyTorch needed.
- **accurate** (`--accurate`): a fine-tuned [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base);
  needs PyTorch, a GPU is recommended.

Models: https://huggingface.co/a290/leakwise-modernbert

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

- Trained and tested on [Samsung CredData](https://github.com/Samsung/CredData); the test repositories were
  split off before training, and all thresholds were set on separate validation repositories.
- CredSweeper's ML model was trained on CredData including these repositories, so its row is not a held-out result.
- gitleaks and detect-secrets use default rules. All scanners ran on the same files on the same machine (Xeon
  E5 v4, 16 threads); the accurate mode used an NVIDIA T600.
- A 48-token variant of the fast model was also run on the test set while tuning for speed; it scored lower
  (per-secret F1 0.648) and was dropped. Its results are in `results/experiments/`.
- `results/` holds every scanner's flagged lines; `score_report.py` recomputes the tables.

## Install

```bash
pip install git+https://github.com/Eh290/leakwise
hf download a290/leakwise-modernbert --local-dir leakwise-model
```

For `--accurate`, install `"leakwise[torch] @ git+https://github.com/Eh290/leakwise"`.

## Use

```bash
leakwise path/to/repo            # scan a directory
leakwise --staged                # only lines added in the staged git diff
leakwise --accurate src/         # larger model
leakwise --json src/             # JSON output
```

Exit code 1 when anything is found. Model directory: `--model`, `$LEAKWISE_MODEL` or `./leakwise-model`.

pre-commit:

```yaml
repos:
  - repo: https://github.com/Eh290/leakwise
    rev: v0.2.0
    hooks:
      - id: leakwise
```

## Limits

- Slower than regex scanners on whole repositories (minutes, not seconds, for millions of lines). On staged
  changes in a pre-commit hook it takes about a second.
- About 15-20% of real secrets are missed and about 15-20% of findings are false alarms on the test set.
- Trained on open-source code only. Keep provider-side secret scanning and rotate leaked keys.

## Reproduce

Needs `pip install ".[torch]"`.

```bash
git clone https://github.com/Samsung/CredData && (cd CredData && python download_data.py --data_dir data)
python build_dataset.py CredData ds                          # repository-level 70/10/20 split
python train.py ds answerdotai/ModernBERT-base runs/v1 1     # accurate model, ~1.5 h on an 8 GB GPU
python build_student.py CredData ds ds2                      # fast-model inputs + extra unlabelled lines
python score_teacher.py runs/v1/model ds2/train.jsonl ds2/extra.jsonl
INIT=jhu-clsp/ettin-encoder-32m MAXLEN=64 python train_student.py ds2 jhu-clsp/ettin-encoder-32m runs/fast
python export_onnx.py runs/fast && python train_quick.py ds2 runs/fast/onnx 0.98
python tune_cascade.py CredData ds/split.json runs/fast/onnx runs/fast/tune.json   # validation only
TOOLS=leakwise python benchmark.py CredData ds/split.json MODEL/fast TOOLS_DIR results/fast.json
TOOLS=leakwise python benchmark.py CredData ds/split.json MODEL TOOLS_DIR results/accurate.json
TOOLS=gitleaks,detect-secrets,credsweeper python benchmark.py CredData ds/split.json MODEL TOOLS_DIR results/tools.json
python score_report.py CredData ds/split.json results/*-flags > results/report.json
python make_report.py MODEL/fast results/report.json results/fast.json results/accurate.json results/tools.json
```

## Licence

Apache-2.0. Training data: CredData (Apache-2.0); this repository contains no training data. The fast model
is fine-tuned from Ettin (MIT).
