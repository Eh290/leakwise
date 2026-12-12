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


def run_gitleaks():
    rep = work + "-gitleaks.json"
    exe = os.path.join(TOOLS, "gitleaks")
    subprocess.run([exe, "dir", work, "--report-format", "json", "--report-path", rep, "--no-banner",
                    "--exit-code", "0", "--max-target-megabytes", "50"], capture_output=True)
    ver = subprocess.run([exe, "version"], capture_output=True, text=True).stdout.strip()
    return f"gitleaks {ver}", {(rel(f["File"]), ln) for f in json.load(open(rep)) for ln in range(f["StartLine"], f["EndLine"] + 1)}


def run_detect_secrets():
    out = subprocess.run([os.path.join(TOOLS, "bench", "bin", "detect-secrets"), "scan", "--all-files", "."],
                         capture_output=True, text=True, cwd=work).stdout
    return "detect-secrets 1.5.0", {(rel(os.path.join(work, f)), h["line_number"]) for f, hs in json.loads(out)["results"].items() for h in hs}


def run_credsweeper():
    # CredSweeper's ML model was trained on CredData, so these held-out repos may be in its training data
    rep = work + "-credsweeper.json"
    subprocess.run([os.path.join(TOOLS, "bench", "bin", "credsweeper"), "--path", work, "--save-json", rep], capture_output=True)
    flag = set()
    for c in json.load(open(rep)):
        for l in c.get("line_data_list", []):
            flag.add((rel(l["path"]), l["line_num"]))
    return "CredSweeper 1.20.2 (trained on CredData)", flag


for key, fn in (("gitleaks", run_gitleaks), ("detect-secrets", run_detect_secrets), ("credsweeper", run_credsweeper)):
    if key in ONLY:
        t = time.time()
        name, flag = fn()
        results.append(score(name, flag, time.time() - t))

json.dump({"test_repos": len(test_repos), "files": len(files), "secret_lines": len(truth), "ignored_x_lines": len(ignore),
           "results": results}, open(OUT, "w"), indent=1)
