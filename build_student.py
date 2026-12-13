"""Build the student (fast model) dataset from the teacher dataset rows.
Student input puts the judged line first so truncation removes context, not the value, and cuts every line the same
way (no label-dependent centring). Also adds extra unlabelled candidate lines from the training repositories, which
the teacher scores for distillation.
usage: build_student.py CREDDATA_DIR DS_DIR OUT_DIR [extra_per_train_row]"""
import json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.candidates import candidate_lines
from leakwise.features import make_text, student_text

SRC, DS, OUT = sys.argv[1:4]
EXTRA = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
os.makedirs(OUT, exist_ok=True)
cache = {}


def lines_of(path):
    if path not in cache:
        cache.clear()
        cache[path] = open(os.path.join(SRC, path), encoding="utf-8").read().split("\n")
    return cache[path]


for split in ("train", "val", "test"):
    rows = [json.loads(l) for l in open(os.path.join(DS, split + ".jsonl"), encoding="utf-8")]
    rows.sort(key=lambda r: (r["path"], r["line"]))
    seen = set()
    with open(os.path.join(OUT, split + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            L = lines_of(r["path"]); i = r["line"] - 1
            seen.add((r["path"], i))
            out = {k: r[k] for k in ("label", "repo", "path", "line") if k in r}
            if "w" in r:
                out["w"] = r["w"]
            out["text"] = student_text(r["path"], L, i)
            out["teacher_text"] = make_text(r["path"], L, i)
            f.write(json.dumps(out) + "\n")
    print(split, len(rows), flush=True)
    if split != "train":
        continue
    # extra unlabelled candidates from training repositories, for teacher soft labels only
    rng = random.Random(11)
    paths = sorted({r["path"] for r in rows}); pool = []
    for p in paths:
        try:
            L = lines_of(p)
        except (UnicodeDecodeError, OSError):
            continue
        pool += [(p, i, rows[0]["repo"] if False else None) for i in candidate_lines(L) if (p, i) not in seen]
    want = int(EXTRA * len(rows)); rng.shuffle(pool); pool = sorted(pool[:want])
    repo_of = {r["path"]: r["repo"] for r in rows}
    with open(os.path.join(OUT, "extra.jsonl"), "w", encoding="utf-8") as f:
        for p, i, _ in pool:
            L = lines_of(p)
            f.write(json.dumps({"label": -1, "repo": repo_of[p], "path": p, "line": i + 1,
                                "text": student_text(p, L, i), "teacher_text": make_text(p, L, i)}) + "\n")
    print("extra", len(pool), "of", "pool", flush=True)
