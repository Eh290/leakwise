"""Accurate mode on the VALIDATION repositories: strict filter + quick cut + teacher (ModernBERT).
phase dump: write teacher inputs for the kept lines; phase eval: read teacher scores and report per-secret F1.
usage: tune_teacher.py dump|eval CREDDATA_DIR SPLIT_JSON FAST_MODEL_DIR WORK_DIR [keep]"""
import csv, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.candidates import candidate_lines
from leakwise.features import make_text
from leakwise.scan import block_end

PHASE, SRC, SPLIT, MODEL, WORK = sys.argv[1:6]
KEEP = float(sys.argv[6]) if len(sys.argv) > 6 else 0.10
val = set(json.load(open(SPLIT))["repos"]["val"])
secrets, truth, ignore, files = [], set(), set(), set()
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        if r["RepoName"] not in val:
            continue
        files.add(r["FilePath"])
        span = tuple((r["FilePath"], ln) for ln in range(int(r["LineStart"]), int(r["LineEnd"]) + 1))
        if r["GroundTruth"] == "T":
            secrets.append(span); truth.update(span)
        elif r["GroundTruth"] == "X":
            ignore.update(span)
ignore -= truth; secrets = list(dict.fromkeys(secrets))
data = []
for p in sorted(files):
    try:
        data.append((p, open(os.path.join(SRC, p), encoding="utf-8").read().split("\n")))
    except (UnicodeDecodeError, OSError):
        pass
jobs = [(p, L, i) for p, L in data for i in candidate_lines(L, strict=True)]
qs = np.load(os.path.join(os.path.dirname(os.path.join(MODEL, "x")), "..", "tune_scores.npz"))["qs"]
assert len(qs) == len(jobs)
sent = np.flatnonzero(qs >= np.quantile(qs, 1 - KEEP))
os.makedirs(WORK, exist_ok=True)
if PHASE == "dump":
    with open(os.path.join(WORK, "acc.jsonl"), "w", encoding="utf-8") as f:
        for k in sent:
            p, L, i = jobs[k]; f.write(json.dumps({"teacher_text": make_text(p, L, i)}) + "\n")
    print("dumped", len(sent)); sys.exit()
ts = np.load(os.path.join(WORK, "acc.teacher.npy"))


def per_secret(idx):
    flagged = set()
    for k in idx:
        p, L, i = jobs[k]; flagged.update((p, ln + 1) for ln in range(i, block_end(L, i) + 1))
    flagged -= ignore
    tp = sum(any(x in flagged for x in s) for s in secrets); fn = len(secrets) - tp
    by_file = {}
    for p, l in flagged:
        by_file.setdefault(p, []).append(l)
    fp = 0
    for p, ls in by_file.items():
        ls.sort(); run = [ls[0]]
        for l in ls[1:] + [None]:
            if l is not None and l == run[-1] + 1:
                run.append(l); continue
            fp += not any((p, x) in truth for x in run)
            if l is not None:
                run = [l]
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    return 2 * pr * rc / max(1e-9, pr + rc), pr, rc


for sub in (KEEP, 0.05, 0.03, 0.02, 0.01):
    cut = np.quantile(qs, 1 - sub); m = qs[sent] >= cut
    best = max(((per_secret(sent[m & (ts >= th)]), th) for th in np.r_[np.arange(0.05, 0.9, 0.05), np.arange(0.9, 0.996, 0.005)]),
               key=lambda x: x[0][0])
    (f1, pr, rc), th = best
    print(f"accurate mode (keep {sub:.0%}, {int(m.sum()):,} lines to ModernBERT): per-secret F1 {f1:.3f} (p {pr:.3f} r {rc:.3f}) threshold {th:.3f}", flush=True)
