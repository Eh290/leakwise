# leakwise

Finds leaked credentials in code with a small transformer, and tells real secrets apart from placeholders,
test values and variable names.

1. A fast filter picks candidate lines (key-like names next to values, known key prefixes, PEM headers,
   high-entropy strings).
2. A linear model drops obvious non-secrets.
3. A fine-tuned [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) judges each remaining
   line with its neighbours. Multi-line keys (PEM, PuTTY, JWK) are reported as one block.

Model: https://huggingface.co/a290/leakwise-modernbert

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

- Trained and tested on [Samsung CredData](https://github.com/Samsung/CredData); test repositories were split
  off before training and the threshold was set on separate validation repositories.
- CredSweeper's ML model was trained on CredData including these repositories, so its row is not a held-out result.
- gitleaks and detect-secrets use default rules. Timings come from different hardware.
- `results/` holds every scanner's flagged lines; `score_report.py` recomputes the table.

## Install

```bash
pip install git+https://github.com/Eh290/leakwise
hf download a290/leakwise-modernbert --local-dir leakwise-model
```

This installs the CPU (ONNX int8) version. For the full model, which finds more secrets, install
`"leakwise[torch] @ git+https://github.com/Eh290/leakwise"`; it uses a GPU when one is available.

## Use

```bash
leakwise path/to/repo            # scan a directory
leakwise --staged                # only lines added in the staged git diff
leakwise --json src/             # JSON output
```

Exit code 1 when anything is found. Model directory: `--model`, `$LEAKWISE_MODEL` or `./leakwise-model`.

pre-commit:

```yaml
repos:
  - repo: https://github.com/Eh290/leakwise
    rev: v0.1.0
    hooks:
      - id: leakwise
```

## Limits

- Much slower than regex scanners on whole repositories; best suited to pre-commit and CI on changed lines.
- About 15% of real secrets are missed and about 15% of findings are false alarms on the test set.
- Trained on open-source code only. Keep provider-side secret scanning and rotate leaked keys.

## Reproduce

Needs `pip install ".[torch]"`.

```bash
git clone https://github.com/Samsung/CredData && (cd CredData && python download_data.py --data_dir data)
python build_dataset.py CredData ds                         # repository-level 70/10/20 split
python train.py ds answerdotai/ModernBERT-base runs/v1 1    # ~1.5 h on an 8 GB GPU
python train_quick.py ds runs/v1
python export_onnx.py runs/v1
TOOLS=leakwise python benchmark.py CredData ds/split.json runs/v1 TOOLS_DIR results/torch.json
TOOLS=leakwise python benchmark.py CredData ds/split.json runs/v1/onnx TOOLS_DIR results/onnx.json
TOOLS=gitleaks,detect-secrets,credsweeper python benchmark.py CredData ds/split.json runs/v1 TOOLS_DIR results/tools.json
python score_report.py CredData ds/split.json results/*-flags > results/report.json
python make_report.py runs/v1 results/report.json results/torch.json results/onnx.json results/tools.json
```

## Licence

Apache-2.0. Training data: CredData (Apache-2.0); this repository contains no training data.
