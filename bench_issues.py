"""Second test set: secrets in GitHub issue reports (Zenodo 17430336, CC-BY-4.0; not used for training or tuning).
Each issue is written to a file; every labelled candidate string is mapped to the line(s) holding it. A candidate is
found when a scanner flags one of its lines. Non-secret candidates that share a line with a secret are left out
(line-level tools cannot separate them). 95% intervals: 2,000 bootstrap resamples over issues.
usage: bench_issues.py CSV MODEL_DIR TOOLS_DIR OUT_JSON      (TOOLS=leakwise,gitleaks,... to choose)"""
import csv, json, os, random, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scanners

CSV, MODEL, TOOLS, OUT = sys.argv[1:5]
csv.field_size_limit(10 ** 9)
rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
key = "Issue_id" if "Issue_id" in rows[0] else "issue_url"

work = tempfile.mkdtemp(prefix="lwissues-")
issues, cands = {}, []
for r in rows:
    iid = r[key]
    if iid not in issues:
        name = f"i{len(issues):05d}.md"
        lines = r["text"].replace("\r\n", "\n").replace("\r", "\n").split("\n")
        issues[iid] = (name, lines)
        open(os.path.join(work, name), "w", encoding="utf-8").write("\n".join(lines))
    name, lines = issues[iid]
    c = r["candidate_string"].strip()
    at = [i + 1 for i, l in enumerate(lines) if c and c in l] or [i + 1 for i, l in enumerate(lines) if c[:20] and c[:20] in l]
    if at:
        cands.append((iid, name, tuple(at), int(r["label"])))
pos_lines = {(n, l) for _, n, at, y in cands if y == 1 for l in at}
cands = [c for c in cands if c[3] == 1 or not any((c[1], l) in pos_lines for l in c[2])]
print(f"{len(issues)} issues, {len(rows)} candidates, {len(cands)} located ({sum(c[3] for c in cands)} secrets)", flush=True)


def metrics(found):
    tp = sum(1 for c, f in zip(cands, found) if f and c[3]); fp = sum(1 for c, f in zip(cands, found) if f and not c[3])
    fn = sum(1 for c, f in zip(cands, found) if not f and c[3])
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return tp, fp, fn, p, r, 2 * p * r / max(1e-9, p + r)


by_issue = {}
for k, c in enumerate(cands):
    by_issue.setdefault(c[0], []).append(k)
groups = list(by_issue.values())
rng = random.Random(7); boots = [[k for _ in groups for k in rng.choice(groups)] for _ in range(2000)]

results = []


def score(name, flagged, secs):
    found = [any((c[1], l) in flagged for l in c[2]) for c in cands]
    tp, fp, fn, p, r, f1 = metrics(found)
    f1s = sorted(_f1([cands[k] for k in b], [found[k] for k in b]) for b in boots)
    res = {"tool": name, "TP": tp, "FP": fp, "FN": fn, "precision": round(p, 4), "recall": round(r, 4), "F1": round(f1, 4),
           "F1_ci95": [round(f1s[49], 4), round(f1s[1949], 4)], "seconds": round(secs, 1)}
    print(json.dumps(res), flush=True); results.append(res)


def _f1(cs, found):
    tp = sum(1 for c, f in zip(cs, found) if f and c[3]); fp = sum(1 for c, f in zip(cs, found) if f and not c[3])
    fn = sum(1 for c, f in zip(cs, found) if not f and c[3])
    return 2 * tp / max(1, 2 * tp + fp + fn)


ONLY = os.environ.get("TOOLS", "leakwise," + ",".join(scanners.ALL)).split(",")
for tool in ONLY:
    t = time.time()
    if tool == "leakwise":
        from leakwise.scan import Scanner
        sc = Scanner(MODEL)
        flag = {(os.path.relpath(h["path"], work), ln) for h in sc.scan_files([os.path.join(work, n) for n, _ in issues.values()])
                for ln in range(h["line"], h["end_line"] + 1)}
        name = f"leakwise ({sc.backend}, threshold {sc.threshold})"
    else:
        name, flag = scanners.ALL[tool](work, TOOLS)
    score(name, flag, time.time() - t)

json.dump({"dataset": os.path.basename(CSV), "issues": len(issues), "candidates": len(cands),
           "secrets": sum(c[3] for c in cands), "results": results}, open(OUT, "w"), indent=1)
