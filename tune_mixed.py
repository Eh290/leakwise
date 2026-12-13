"""Choose the fast-mode thresholds on two VALIDATION sets: CredData validation repositories (per-secret F1) and the
issue-report validation split (per-candidate F1). Objective: the mean of the two F1 scores. Test data is not read.
usage: tune_mixed.py CREDDATA_DIR SPLIT_JSON ISSUE_VAL_CSV MODEL_DIR OUT_JSON"""
import csv, glob, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.candidates import PREFIXES, candidate_lines
from leakwise.features import student_text
from leakwise.quick import Quick, focus
from leakwise.scan import Scanner, block_end, ignored

SRC, SPLIT, ISSUES, MODEL, OUT = sys.argv[1:6]
csv.field_size_limit(10 ** 9)

# CredData validation repositories
val = set(json.load(open(SPLIT))["repos"]["val"])
secrets, truth, xs, files = [], set(), set(), set()
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        if r["RepoName"] not in val:
            continue
        files.add(r["FilePath"])
        span = tuple((r["FilePath"], ln) for ln in range(int(r["LineStart"]), int(r["LineEnd"]) + 1))
        if r["GroundTruth"] == "T":
            secrets.append(span); truth.update(span)
        elif r["GroundTruth"] == "X":
            xs.update(span)
xs -= truth; secrets = list(dict.fromkeys(secrets))
docs = []
for p in sorted(files):
    try:
        docs.append(("c", p, open(os.path.join(SRC, p), encoding="utf-8").read().split("\n")))
    except (UnicodeDecodeError, OSError):
        pass

# issue-report validation split
cands, seen = [], {}
for r in csv.DictReader(open(ISSUES, encoding="utf-8")):
    if r["Issue_id"] not in seen:
        seen[r["Issue_id"]] = f"issue{len(seen)}.md"
        docs.append(("i", seen[r["Issue_id"]], r["text"].replace("\r\n", "\n").replace("\r", "\n").split("\n")))
    lines = docs[-1][2] if docs[-1][1] == seen[r["Issue_id"]] else next(d[2] for d in docs if d[1] == seen[r["Issue_id"]])
    c = r["candidate_string"].strip()
    at = tuple(i for i, l in enumerate(lines) if c and c in l)
    if at:
        cands.append((seen[r["Issue_id"]], at, int(r["label"])))
pos = {(n, i) for n, at, y in cands if y for i in at}
cands = [c for c in cands if c[2] or not any((c[0], i) in pos for i in c[1])]

t = time.time()
jobs = [(kind, p, L, i) for kind, p, L in docs for i in candidate_lines(L, strict=True) if not ignored(L[i])]
texts = [student_text(p, L, i) for _, p, L, i in jobs]
kind = np.array([j[0] for j in jobs])
known = np.array([bool(PREFIXES.search(L[i])) for _, _, L, i in jobs])
q = Quick(MODEL, 0.0)
qs = 1 / (1 + np.exp(-(q.vec.transform([focus(x) for x in texts]) @ q.coef + q.b)))
print(f"{len(jobs):,} candidates ({(kind == 'c').sum():,} CredData, {(kind == 'i').sum():,} issues); prep {time.time() - t:.0f}s", flush=True)

cq = qs[kind == "c"]
top = (qs >= np.quantile(cq, 0.90)) | known  # nothing below CredData's top 10% by the quick stage is ever sent
sc = Scanner(MODEL, batch_size=256)
ms = np.zeros(len(texts)); idx = np.flatnonzero(top)
t = time.time(); ms[idx] = sc.score([texts[k] for k in idx]); print(f"model: {len(idx):,} lines in {time.time() - t:.0f}s", flush=True)


def f1_cred(mask):
    flagged = set()
    for k in np.flatnonzero(mask & (kind == "c")):
        _, p, L, i = jobs[k]
        flagged.update((p, ln + 1) for ln in range(i, block_end(L, i) + 1))
    flagged -= xs
    tp = sum(any(x in flagged for x in s) for s in secrets)
    by = {}
    for p, l in flagged:
        by.setdefault(p, []).append(l)
    fp = 0
    for p, ls in by.items():
        ls.sort(); run = [ls[0]]
        for l in ls[1:] + [None]:
            if l is not None and l == run[-1] + 1:
                run.append(l); continue
            fp += not any((p, x) in truth for x in run)
            if l is not None:
                run = [l]
    return 2 * tp / max(1, 2 * tp + fp + len(secrets) - tp)


def f1_issue(mask):
    flagged = {(jobs[k][1], jobs[k][3]) for k in np.flatnonzero(mask & (kind == "i"))}
    found = [any((n, i) in flagged for i in at) for n, at, _ in cands]
    tp = sum(f and y for f, (_, _, y) in zip(found, cands)); fp = sum(f and not y for f, (_, _, y) in zip(found, cands))
    fn = sum(y and not f for f, (_, _, y) in zip(found, cands))
    return 2 * tp / max(1, 2 * tp + fp + fn)


best = {}
for keep in (0.1, 0.05, 0.03, 0.02):
    qt = float(np.quantile(cq, 1 - keep))
    sent = (qs >= qt) | known
    for mt in np.arange(0.05, 0.996, 0.025):
        a, b = f1_cred(sent & (ms >= mt)), f1_issue(sent & (ms >= mt))
        r = {"keep": keep, "quick_threshold": qt, "model_threshold": round(float(mt), 3), "creddata_f1": a, "issues_f1": b,
             "mean_f1": (a + b) / 2, "sent_creddata": int((sent & (kind == "c")).sum())}
        if keep not in best or r["mean_f1"] > best[keep]["mean_f1"]:
            best[keep] = r
for k, r in best.items():
    print(f"send {k:>4.0%}: CredData per-secret F1 {r['creddata_f1']:.3f}, issues F1 {r['issues_f1']:.3f}, mean {r['mean_f1']:.3f} "
          f"(model threshold {r['model_threshold']}, {r['sent_creddata']:,} CredData lines sent)", flush=True)
json.dump({"best": {str(k): v for k, v in best.items()}}, open(OUT, "w"), indent=1)
