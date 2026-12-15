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

Three held-out test sets, with everything the model saw in training or validation removed (`build_cleansets.py`).
F1 with 95% bootstrap intervals (resampled by repository or by issue); time is the whole scan on 8 CPU cores
(Xeon E5 v4).

| Scanner | CredData | Time | Issue reports | Time | Issue reports, wild | Time |
|---|---|---|---|---|---|---|
| **leakwise 0.4.0 fast** | **0.778** (0.73-0.83) | 105 s | **0.871** (0.85-0.89) | 38 s | **0.657** (0.51-0.77) | 8 s |
| CredSweeper 1.20.2, ML retrained on CredData training repos | 0.965 | 169 s | 0.503 | 86 s | 0.077 | 16 s |
| Betterleaks 1.10.1 | 0.615 | 3 s | 0.692 | 7 s | 0.630 | 2 s |
| gitleaks 8.30.1 | 0.409 | 7 s | 0.741 | 8 s | 0.604 | 3 s |
| detect-secrets 1.5.0 | 0.435 | 77 s | 0.368 | 27 s | 0.167 | 6 s |
| Kingfisher 2.22.0 | 0.181 | 17 s | 0.243 | 22 s | 0.182 | 19 s |
| TruffleHog 3.100.1 | 0.046 | 7 s | 0.226 | 22 s | 0.059 | 6 s |

leakwise precision / recall: CredData 0.784 / 0.772, issue reports 0.953 / 0.802, wild 0.511 / 0.920.

- The wild set has only 25 real secrets: leakwise, Betterleaks and gitleaks are tied there.
- On the full test sets, before removing the overlap, leakwise scores 0.775 / 0.872 / 0.643
  (`results/v0.4.0.json`). 0.3.0 scored 0.770 / 0.880 / 0.581 and took about 1.5x as long on the first two.
- 0.4.0 was chosen from several candidate models after seeing their scores on the full test sets, which can
  favour it slightly.
- **CredData**: 108 test repositories of [Samsung CredData](https://github.com/Samsung/CredData), 3,035 secrets;
  each secret counts once. CredSweeper's model was retrained on the same training repositories as leakwise, so
  this column is a fair comparison for it.
- **Issue reports**: GitHub issue texts from the
  [secret-leak issue-report dataset](https://zenodo.org/records/17430336) (test split, 4,791 issues with 656 real
  secrets; "wild" = 1,334 issues from other repositories with 25). Scored per candidate.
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

`build_hubsets.py` writes the training, validation and test sets from CredData and the issue-report data, and
`build_cleansets.py` removes the overlap from the test sets;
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
