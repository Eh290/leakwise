"""Write the leakwise datasets for kmnx-hub as JSONL.
Training: train.jsonl ({text, label, target}: CredData + issue rows with teacher scores, plus target-only extra rows),
val.jsonl ({text, label, w}). Scan sets (benchkit.ScanSet format): creddata-val, creddata-test (per secret, by
repository), issues-val, issues-test, issues-wild (per candidate, by issue).
usage: build_hubsets.py DS3_DIR CREDDATA_DIR SPLIT_JSON ISSUES_DATA_DIR OUT_DIR"""
import csv, glob, json, os, sys

import numpy as np

DS, SRC, SPLIT, ISS, OUT = sys.argv[1:6]
os.makedirs(OUT, mode=0o700, exist_ok=True)
csv.field_size_limit(10 ** 9)


def write(name, rows):
    path = os.path.join(OUT, name + ".jsonl")
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8") as f:
        n = 0
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    os.chmod(path, 0o600)
    print(f"{name}: {n:,} rows", flush=True)


def rows(name):
    return (json.loads(l) for l in open(os.path.join(DS, name + ".jsonl"), encoding="utf-8"))


def training():
    tt = np.load(os.path.join(DS, "train.teacher.npy"))
    for r, t in zip(rows("train"), tt, strict=True):
        yield {"text": r["text"], "label": int(r["label"]), "target": round(float(t), 5)}
    et = np.load(os.path.join(DS, "extra.teacher.npy"))
    for r, t in zip(rows("extra"), et, strict=True):
        yield {"text": r["text"], "target": round(float(t), 5)}


write("train", training())
write("val", ({"text": r["text"], "label": int(r["label"]), "w": r.get("w", 1.0)} for r in rows("val")))

split = json.load(open(SPLIT))["repos"]
meta = [r for f in sorted(glob.glob(os.path.join(SRC, "meta", "*.csv"))) for r in csv.DictReader(open(f, encoding="utf-8"))]


def creddata(part):
    keep, files = set(split[part]), {}
    for r in meta:
        if r["RepoName"] in keep:
            files.setdefault((r["RepoName"], r["FilePath"]), []).append([int(r["LineStart"]), int(r["LineEnd"]), r["GroundTruth"]])
    bad = 0
    for (repo, path), spans in sorted(files.items()):
        full = os.path.join(SRC, path)
        if not os.path.exists(full):
            continue
        raw = open(full, "rb").read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text, bad = raw.decode("utf-8", errors="replace"), bad + 1
        yield {"repo": repo, "path": path, "text": text, "scoring": "runs", "spans": spans}
    if bad:
        print(f"  {bad} files were not UTF-8 (undecodable bytes replaced)")


def issues(name):
    data = list(csv.DictReader(open(os.path.join(ISS, name + ".csv"), encoding="utf-8")))
    key = "Issue_id" if "Issue_id" in data[0] else "issue_url"
    docs, order = {}, []
    for r in data:
        iid = r[key]
        if iid not in docs:
            docs[iid] = (r["text"].replace("\r\n", "\n").replace("\r", "\n"), [])
            order.append(iid)
        lines = docs[iid][0].split("\n")
        c = r["candidate_string"].strip()
        at = [i + 1 for i, l in enumerate(lines) if c and c in l] or [i + 1 for i, l in enumerate(lines) if c[:20] and c[:20] in l]
        if at:
            docs[iid][1].append([at, "T" if int(r["label"]) else "F"])
    for k, iid in enumerate(order):
        text, cands = docs[iid]
        pos = {l for at, g in cands if g == "T" for l in at}
        cands = [c for c in cands if c[1] == "T" or not pos.intersection(c[0])]  # line-level tools cannot split a shared line
        if cands:
            yield {"repo": f"i{k:05d}", "path": f"i{k:05d}.md", "text": text, "scoring": "candidates", "cands": cands}


write("creddata-val", creddata("val"))
write("creddata-test", creddata("test"))
write("issues-val", issues("val"))
write("issues-test", issues("test"))
write("issues-wild", issues("test_wild"))
