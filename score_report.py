"""Re-score saved benchmark flags two ways, with repository-level bootstrap 95% intervals.
- per line: CredData's rule (every line of a multi-line key counts).
- per secret: each labelled secret (one CredData T row, possibly many lines) counts once and is found when any of its
  lines is flagged; flagged lines are grouped into findings (runs of consecutive flagged lines in one file), and a
  finding is a false alarm when none of its lines is a secret. Findings made only of uncertain (X) lines are ignored.
usage: score_report.py CREDDATA_DIR SPLIT_JSON FLAGS_DIR [FLAGS_DIR ...] > OUT.json"""
import csv, glob, json, os, random, sys

SRC, SPLIT, DIRS = sys.argv[1], sys.argv[2], sys.argv[3:]
test = set(json.load(open(SPLIT))["repos"]["test"])
secrets, truth, ignore = [], set(), set()
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        if r["RepoName"] not in test:
            continue
        span = [(r["FilePath"], ln) for ln in range(int(r["LineStart"]), int(r["LineEnd"]) + 1)]
        if r["GroundTruth"] == "T":
            secrets.append((r["RepoName"], tuple(span))); truth.update(span)
        elif r["GroundTruth"] == "X":
            ignore.update(span)
ignore -= truth
secrets = list(dict.fromkeys(secrets))
repo_of_path = {p: rp for rp, span in secrets for p, _ in span}
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        if r["RepoName"] in test:
            repo_of_path.setdefault(r["FilePath"], r["RepoName"])
repos = sorted(test)


def counts(flagged):
    """Per-repo counts: line tp/fp/fn and secret found/missed/false findings."""
    flagged = {(p, l) for p, l in flagged if (p, l) not in ignore}
    c = {r: [0, 0, 0, 0, 0, 0] for r in repos}  # ltp lfp lfn  stp sfn sfp
    for k in truth:
        c[repo_of_path[k[0]]][0 if k in flagged else 2] += 1
    for k in flagged - truth:
        if k[0] in repo_of_path:
            c[repo_of_path[k[0]]][1] += 1
    for rp, span in secrets:
        c[rp][3 if any(k in flagged for k in span) else 4] += 1
    by_file = {}
    for p, l in flagged:
        by_file.setdefault(p, []).append(l)
    for p, ls in by_file.items():
        if p not in repo_of_path:
            continue
        ls.sort(); run = [ls[0]]
        for l in ls[1:] + [None]:
            if l is not None and l == run[-1] + 1:
                run.append(l); continue
            if not any((p, x) in truth for x in run):
                c[repo_of_path[p]][5] += 1
            if l is not None:
                run = [l]
    return c


def metrics(c, rs):
    t = [sum(c[r][i] for r in rs) for i in range(6)]
    out = {}
    for name, tp, fp, fn in (("line", t[0], t[1], t[2]), ("secret", t[3], t[5], t[4])):
        p = tp / max(1, tp + fp); rc = tp / max(1, tp + fn); f1 = 2 * p * rc / max(1e-9, p + rc)
        out[name] = {"TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": rc, "F1": f1}
    return out


tools = {}
for d in DIRS:
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        j = json.load(open(f))
        tools[j["tool"]] = counts([tuple(x) for x in j["flagged"]])
rng = random.Random(7); B = 2000
samples = [[rng.choice(repos) for _ in repos] for _ in range(B)]
res = {"test_repos": len(repos), "secrets": len(secrets), "secret_lines": len(truth), "bootstrap": B, "tools": {}}
boot = {}
for name, c in tools.items():
    m = metrics(c, repos)
    boot[name] = {k: [metrics(c, s)[k]["F1"] for s in samples] for k in ("line", "secret")}
    for k in m:
        v = sorted(boot[name][k]); m[k]["F1_ci95"] = [v[int(0.025 * B)], v[int(0.975 * B) - 1]]
        m[k] = {a: (round(b, 4) if isinstance(b, float) else [round(x, 4) for x in b] if isinstance(b, list) else b) for a, b in m[k].items()}
    res["tools"][name] = m
ref = next((n for n in tools if n.startswith("leakwise (torch")), None)
if ref:
    res["F1_gap_vs_" + ref] = {}
    for n in tools:
        if n == ref:
            continue
        g = {}
        for k in ("line", "secret"):
            d = sorted(a - b for a, b in zip(boot[ref][k], boot[n][k]))
            g[k] = {"mean": round(sum(d) / B, 4), "ci95": [round(d[int(0.025 * B)], 4), round(d[int(0.975 * B) - 1], 4)],
                    "share_ref_better": round(sum(x > 0 for x in d) / B, 4)}
        res["F1_gap_vs_" + ref][n] = g
json.dump(res, sys.stdout, indent=1)
