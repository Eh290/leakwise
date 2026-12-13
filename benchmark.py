"""Score leakwise and other scanners on the held-out CredData repos, line level.
Counting follows CredData: a flagged line that is labelled T is a TP; any other flagged line (labelled F or not
labelled) is a FP; a T line that is not flagged is a FN. Lines labelled X (uncertain) are ignored.
usage: benchmark.py CREDDATA_DIR SPLIT_JSON MODEL_DIR TOOLS_DIR OUT_JSON
"""
import csv, glob, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SRC, SPLIT, MODEL, TOOLS, OUT = sys.argv[1:6]
test_repos = set(json.load(open(SPLIT))["repos"]["test"])

truth, ignore, files = set(), set(), set()
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        if r["RepoName"] not in test_repos:
            continue
        files.add(r["FilePath"])
        for ln in range(int(r["LineStart"]), int(r["LineEnd"]) + 1):
            key = (r["FilePath"], ln)
            if r["GroundTruth"] == "T":
                truth.add(key)
            elif r["GroundTruth"] == "X":
                ignore.add(key)
ignore -= truth
files = sorted(p for p in files if os.path.exists(os.path.join(SRC, p)))

# copy the held-out files into one tree so every tool scans exactly the same files
work = tempfile.mkdtemp(prefix="ssbench-")
for p in files:
    dst = os.path.join(work, p)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(os.path.join(SRC, p), "rb") as a, open(dst, "wb") as b:
        b.write(a.read())


def rel(path):
    path = os.path.abspath(path)
    return os.path.relpath(path, work) if path.startswith(work) else path


def score(name, flagged, secs):
    flagged = {k for k in flagged if k not in ignore}
    tp = len(flagged & truth); fp = len(flagged - truth); fn = len(truth - flagged)
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn); f1 = 2 * p * r / max(1e-9, p + r)
    res = {"tool": name, "TP": tp, "FP": fp, "FN": fn, "precision": round(p, 4), "recall": round(r, 4), "F1": round(f1, 4),
           "seconds": round(secs, 1)}
    print(json.dumps(res), flush=True)
    # flagged positions (path, line) only, no file content; used by score_report.py for per-secret counts and CIs
    flags_dir = os.path.splitext(OUT)[0] + "-flags"
    os.makedirs(flags_dir, exist_ok=True)
    slug = name.split(" (")[0].split(" ")[0].lower() + ("" if not name.startswith("leakwise") else "-" + name.split("(")[1].split(",")[0])
    json.dump({"tool": name, "flagged": sorted(flagged)}, open(os.path.join(flags_dir, slug + ".json"), "w"))
    return res


results = []

ONLY = set(os.environ.get("TOOLS", "leakwise,gitleaks,detect-secrets,credsweeper").split(","))
if "leakwise" in ONLY:
    t = time.time()
    from leakwise.scan import Scanner
    sc = Scanner(MODEL)
    flag = set()
    for hit in sc.scan_files([os.path.join(work, p) for p in files]):
        for ln in range(hit["line"], hit["end_line"] + 1):
            flag.add((rel(hit["path"]), ln))
    results.append(score(f"leakwise ({sc.backend}, threshold {sc.threshold})", flag, time.time() - t))


import scanners

for key, fn in scanners.ALL.items():
    if key in ONLY:
        t = time.time()
        name, flag = fn(work, TOOLS)
        results.append(score(name, flag, time.time() - t))

json.dump({"test_repos": len(test_repos), "files": len(files), "secret_lines": len(truth), "ignored_x_lines": len(ignore),
           "results": results}, open(OUT, "w"), indent=1)
