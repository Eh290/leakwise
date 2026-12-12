"""Build train/val/test rows from a downloaded CredData checkout.

Split is by repository (no repo in two splits). Labels: GroundTruth T = secret, F = not a secret,
X (uncertain) is dropped. Unlabelled candidate lines from train/val repos are added as negatives, the same way
the CredData benchmark counts any detection on an unlabelled line as a false positive.
usage: build_dataset.py CREDDATA_DIR OUT_DIR
"""
import csv, glob, hashlib, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.candidates import is_candidate
from leakwise.features import make_text

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


TARGET = {"train": 0.70, "val": 0.10, "test": 0.20}
UNLAB_RATE = {"train": 0.10, "val": 0.20}  # val rows carry weight 1/rate so threshold F1 reflects real scan density
SPLIT = {}


def make_split(t_count: dict) -> None:
    """Whole repos per split, balanced on secret-line count: repos in hash order, each to the split furthest below target."""
    got = {k: 0 for k in TARGET}
    total = sum(t_count.values()) or 1
    order = sorted(t_count, key=lambda r: hashlib.sha256(f"leakwise-split-{r}".encode()).hexdigest())
    for r in sorted(order, key=lambda r: -t_count[r]):  # place big repos first, ties broken by hash order
        sp = min(TARGET, key=lambda k: got[k] / total - TARGET[k])
        SPLIT[r] = sp; got[sp] += t_count[r]


def split_of(repo: str) -> str:
    return SPLIT.get(repo, "train")


meta = {}  # (filepath, line0) -> (label, center, category)
repos = set()
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        repos.add(r["RepoName"])
        if r["GroundTruth"] not in ("T", "F"):
            meta[(r["FilePath"], int(r["LineStart"]) - 1)] = ("X", None, r["Category"])
            continue
        center = int(r["ValueStart"]) if r["ValueStart"] not in ("", "-1") else None
        key = (r["FilePath"], int(r["LineStart"]) - 1)
        old = meta.get(key)
        lab = 1 if r["GroundTruth"] == "T" else 0
        if old is None or (old[0] != "X" and lab > old[0]):  # a line with any true credential is a secret line
            meta[key] = (lab, center, r["Category"])

tcount = {r: 0 for r in repos}
for (path, _), m in meta.items():
    if m[0] == 1:
        tcount[path.split("/")[1]] += 1
make_split(tcount)
files = {}
for path, _ in meta:
    files.setdefault(path, None)
rows = {"train": [], "val": [], "test": []}
st = Counter()
rnd = random.Random(7)
by_repo = {}
for path in sorted(files):
    by_repo.setdefault(path.split("/")[1], []).append(path)
for repo, paths in sorted(by_repo.items()):
    sp = split_of(repo)
    for path in paths:
        fp = os.path.join(SRC, path)
        if not os.path.exists(fp):
            st["missing_file"] += 1
            continue
        lines = open(fp, encoding="utf-8", errors="replace").read().split("\n")
        for i, line in enumerate(lines):
            m = meta.get((path, i))
            if m is not None:
                if m[0] == "X":
                    st["x_dropped"] += 1
                    continue
                lab, center, cat = m
                st[f"{sp}_{'T' if lab else 'F'}"] += 1
                st["labelled_candidate" if is_candidate(line) else "labelled_not_candidate"] += 1
                if lab:
                    st["T_candidate" if is_candidate(line) else "T_missed_by_filter"] += 1
                rows[sp].append({"text": make_text(path, lines, i, center), "label": lab, "repo": repo, "path": path,
                                 "line": i + 1, "category": cat, "source": "meta"})
            elif sp != "test" and rnd.random() < UNLAB_RATE[sp] and is_candidate(line):
                st[f"{sp}_unlabelled_neg"] += 1
                rows[sp].append({"text": make_text(path, lines, i), "label": 0, "repo": repo, "path": path,
                                 "line": i + 1, "category": "", "source": "unlabelled", "w": round(1 / UNLAB_RATE[sp], 2)})
for sp, rs in rows.items():
    rnd.shuffle(rs)
    with open(os.path.join(OUT, f"{sp}.jsonl"), "w") as fo:
        fo.writelines(json.dumps(r) + "\n" for r in rs)
json.dump({"repos": {sp: sorted(r for r, x in SPLIT.items() if x == sp) for sp in TARGET}, "stats": st},
          open(os.path.join(OUT, "split.json"), "w"), indent=1)
print(json.dumps(st, indent=1))
print({sp: len(rs) for sp, rs in rows.items()})
