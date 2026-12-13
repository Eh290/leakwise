"""Choose the fast-mode thresholds on the VALIDATION repositories: quick (linear) cut and small-model threshold,
for the best per-secret F1 within a budget of lines sent to the small model. Test repositories are not touched.
usage: tune_cascade.py CREDDATA_DIR SPLIT_JSON MODEL_DIR OUT_JSON"""
import csv, glob, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.candidates import candidate_lines
from leakwise.features import student_text
from leakwise.quick import Quick
from leakwise.scan import Scanner, block_end

SRC, SPLIT, MODEL, OUT = sys.argv[1:5]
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
t = time.time(); jobs = [(p, L, i) for p, L in data for i in candidate_lines(L, strict=True)]; t_filter = time.time() - t
texts = [student_text(p, L, i) for p, L, i in jobs]
cfg = json.load(open(os.path.join(MODEL, "leakwise.json")))
cache = os.path.join(os.path.dirname(OUT), "tune_scores.npz")
if os.path.exists(cache):
    c = np.load(cache); qs, ms, t_quick, t_model = c["qs"], c["ms"], float(c["tq"]), float(c["tm"])
else:
    from leakwise.quick import focus
    t = time.time(); q = Quick(MODEL, 0.0); z = q.vec.transform([focus(x) for x in texts]) @ q.coef + q.b
    qs = 1 / (1 + np.exp(-z)); t_quick = time.time() - t
    sc = Scanner(MODEL, batch_size=256)
    top = np.flatnonzero(qs >= np.quantile(qs, 0.90))  # only the top 10% by the quick stage can be sent to the model
    t = time.time(); ms = np.zeros(len(texts)); ms[top] = sc.score([texts[k] for k in top]); t_model = (time.time() - t) * len(texts) / len(top)
    np.savez(cache, qs=qs, ms=ms, tq=t_quick, tm=t_model)
from leakwise.candidates import PREFIXES
known = np.array([bool(PREFIXES.search(L[i])) for p, L, i in jobs])
c = np.load(cache)
scored = c["scored"] if "scored" in c.files else (ms != 0)
need = np.flatnonzero(known & ~scored)
if len(need):
    sc = Scanner(MODEL, batch_size=256); ms = ms.copy(); ms[need] = sc.score([texts[k] for k in need]); scored = scored | known
    np.savez(cache, qs=qs, ms=ms, tq=t_quick, tm=t_model, scored=scored)
print(f"known-format lines: {known.sum():,} ({known.mean():.2%}); {len(need):,} newly scored", flush=True)
rate = len(texts) / t_model
print(f"val: {len(data)} files, {sum(len(L) for _, L in data):,} lines, {len(texts):,} strict candidates; filter {t_filter:.0f}s "
      f"quick {t_quick:.0f}s model {t_model:.0f}s ({rate:.0f} lines/s)", flush=True)


def per_secret(mask):
    flagged = set()
    for k in np.flatnonzero(mask):
        p, L, i = jobs[k]
        flagged.update((p, ln + 1) for ln in range(i, block_end(L, i) + 1))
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


rows = []
for keep in (0.1, 0.05, 0.03, 0.02, 0.01):
    qt = np.quantile(qs, 1 - keep) if keep < 1 else -1
    sent = (qs >= qt) | known
    for mt in np.r_[np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.996, 0.025)]:
        f1, pr, rc = per_secret(sent & (ms >= mt))
        rows.append({"keep": keep, "quick_threshold": float(qt), "model_threshold": round(float(mt), 3), "F1": f1, "precision": pr,
                     "recall": rc, "sent": int(sent.sum())})
best = {}
for r in rows:
    if r["keep"] not in best or r["F1"] > best[r["keep"]]["F1"]:
        best[r["keep"]] = r
for k, r in best.items():
    print(f"send {k:>4.0%} ({r['sent']:,} lines, ~{r['sent'] / rate:.0f}s model): per-secret F1 {r['F1']:.3f} "
          f"(p {r['precision']:.3f} r {r['recall']:.3f}) model threshold {r['model_threshold']}", flush=True)
json.dump({"val_candidates": len(texts), "rate": rate, "best": {str(k): v for k, v in best.items()}}, open(OUT, "w"), indent=1)
