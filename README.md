# leakwise

Finds leaked credentials in code with small transformer models, and tells real secrets apart from placeholders,
test values and variable names.

1. A filter picks candidate lines: known key formats, PEM headers, high-entropy strings, and key-like names
   with a value assigned. Placeholders, embedded images and long data blobs are skipped.
2. A linear model (character n-grams and words) keeps the most suspicious ~3% of the rest. Lines in a known key
   format always go on.
3. A transformer judges each remaining line with its file type and neighbours. Multi-line keys (PEM, PuTTY,
   JWK) are reported as one block.

Two modes:

- **fast** (default): the first 6 of the 10 layers of [Ettin-32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m)
  (27M parameters), int8 ONNX on CPU, no PyTorch needed.
- **accurate** (`--accurate`): a fine-tuned [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base);
  needs PyTorch, a GPU is recommended.

Models: https://huggingface.co/a290/leakwise-modernbert

## Results (v0.4.0, fast mode)

Three held-out test sets, none used for training or tuning. F1 with 95% bootstrap intervals (resampled by
repository or by issue); time is the whole scan on 8 CPU cores (Xeon E5 v4).

| Scanner | CredData | Time | Issue reports | Time | Issue reports, wild | Time |
|---|---|---|---|---|---|---|
| **leakwise 0.4.0 fast** | **0.775** (0.72-0.83) | 102 s | **0.872** (0.85-0.89) | 52 s | **0.643** (0.51-0.75) | 9 s |
| leakwise 0.3.0 fast | 0.770 (0.71-0.83) | 156 s | 0.880 (0.86-0.90) | 72 s | 0.581 (0.45-0.70) | 10 s |
| CredSweeper 1.20.2, ML retrained on CredData training repos | 0.963 | 172 s | 0.517 | 115 s | 0.089 | 17 s |
| Betterleaks 1.10.1 | 0.612 | 3 s | 0.660 | 9 s | 0.635 | 3 s |
| gitleaks 8.30.1 | 0.409 | 7 s | 0.728 | 11 s | 0.613 | 3 s |
| detect-secrets 1.5.0 | 0.430 | 76 s | 0.371 | 39 s | 0.179 | 7 s |
| Kingfisher 2.22.0 | 0.181 | 17 s | 0.240 | 23 s | 0.205 | 18 s |
| TruffleHog 3.100.1 | 0.046 | 7 s | 0.222 | 25 s | 0.100 | 6 s |

leakwise 0.4.0 precision / recall: CredData 0.781 / 0.769, issue reports 0.936 / 0.816, wild 0.491 / 0.931.

0.4.0 against 0.3.0: about a third faster (smaller model, fewer lines sent to it), F1 within the intervals on
CredData and issue reports, higher on the wild set. Markdown and text files get their own threshold.

- **CredData**: 108 test repositories of [Samsung CredData](https://github.com/Samsung/CredData), 3,060 secrets;
  each secret counts once. CredSweeper's model was retrained on the same training repositories as leakwise, so
  this column is a fair comparison for it.
- **Issue reports**: GitHub issue texts from the
  [secret-leak issue-report dataset](https://zenodo.org/records/17430336) (test split, 6,408 candidates;
  "wild" = 1,482 candidates from other repositories). Scored per candidate.
- All tools ran with default rules and online verification off, on the same files and machine.
- Accurate mode (ModernBERT) is unchanged from 0.2.0: CredData F1 0.838 on a T600 GPU.

## Install

```bash
pip install git+https://github.com/Eh290/leakwise
```

The fast model (35 MB) downloads from Hugging Face on first run into `~/.cache/leakwise`. For `--accurate`,
install `"leakwise[torch] @ git+https://github.com/Eh290/leakwise"` (the model adds 580 MB).

## Use

```bash
leakwise path/to/repo              # scan files and directories
leakwise --staged                  # lines added in the staged git diff (pre-commit)
leakwise --diff origin/main        # lines added on this branch (pull request CI)
leakwise --history                 # lines added by every commit, all branches
leakwise --format sarif -o r.sarif # also: text (default), json
leakwise --accurate src/           # larger model
```

Each finding shows path, line, type (provider name for known formats, e.g. `github-pat`, otherwise
`password`, `token`, `private-key` and so on) and score. Secret values are redacted unless `--show-secrets`.
Exit code 1 when anything is found.

Silencing findings:

- add `leakwise:ignore` in a comment on the line (`gitleaks:allow` and `pragma: allowlist secret` also work)
- skip paths with `--exclude 'vendor/'` or a `.leakwiseignore` file (one glob per line)
- `leakwise --write-baseline .leakwise-baseline.json .` records current findings; `--baseline FILE` hides them
  later. The baseline holds hashes, not secrets.

pre-commit:

```yaml
repos:
  - repo: https://github.com/Eh290/leakwise
    rev: v0.4.0
    hooks:
      - id: leakwise
```

GitHub Actions (checks the lines a pull request adds):

```yaml
- uses: actions/checkout@v4
  with: {fetch-depth: 0}
- uses: Eh290/leakwise@v0.4.0
```

## Limits

- Slower than regex scanners on whole repositories (minutes, not seconds, for millions of lines). On staged
  changes in a pre-commit hook it takes about a second.
- Misses about 15-25% of secrets on the test sets; in text with very few real secrets (the wild set) more than
  half of the findings are false alarms, often UUIDs and hashes.
- Keep provider-side secret scanning and rotate leaked keys.

## Reproduce

`build_hubsets.py` writes the training, validation and test sets from CredData and the issue-report data;
`leakwise_bench.py` builds a scanner from a trained encoder, tunes it on the validation sets (`mode: tune`) and
runs the held-out tests against the other scanners (`mode: test`, `scanners.py`). `benchkit.py` holds the
scoring. The 0.4.0 encoder is the first 6 layers of [Ettin-32M](https://huggingface.co/jhu-clsp/ettin-encoder-32m)
(`num_hidden_layers: 6` in its config), trained 3 epochs at lr 8e-5 and 64 tokens on targets of 30% hard label
and 70% the accurate model's score. The 0.2.0 scripts (`train.py`,
`train_student.py`, `benchmark.py`, `score_report.py`) still reproduce the accurate model and the 0.2.0 table.

## Licence

Apache-2.0. Training data: CredData (Apache-2.0) and the secret-leak issue-report dataset (CC BY 4.0,
https://zenodo.org/records/17430336); this repository contains no training data. The fast model is fine-tuned
from Ettin (MIT). Secret type names come from gitleaks' rule catalog (MIT, `leakwise/data/rules.LICENSE`).
