"""Add the issue-report dataset (Zenodo 17430336, CC-BY-4.0) to the fast model's training data.
Each labelled candidate becomes one line example (the line holding the candidate, with its neighbours), labelled by the
dataset. Non-secret candidates on a line that also holds a secret are dropped. train.csv -> training rows,
val.csv -> validation rows; the test splits are never read here.
usage: build_issue_rows.py ISSUE_DATA_DIR DS2_DIR DS3_DIR"""
import csv, json, os, shutil, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.features import student_text, make_text

SRC, DS2, DS3 = sys.argv[1:4]
csv.field_size_limit(10 ** 9)
os.makedirs(DS3, exist_ok=True)


def rows_for(split):
    out = {}
    for r in csv.DictReader(open(os.path.join(SRC, f"{split}.csv"), encoding="utf-8")):
        lines = r["text"].replace("\r\n", "\n").replace("\r", "\n").split("\n")
        c = r["candidate_string"].strip()
        for i in [i for i, l in enumerate(lines) if c and c in l][:3]:
            key = (r["Issue_id"], i)
            y = int(r["label"])
            if key in out:
                out[key]["label"] = max(out[key]["label"], y)
                continue
            out[key] = {"label": y, "repo": "issue:" + r["Issue_id"], "path": "issue.md", "line": i + 1, "w": 1.0,
                        "text": student_text("issue.md", lines, i), "teacher_text": make_text("issue.md", lines, i)}
    return list(out.values())


for split in ("train", "val"):
    rows = rows_for(split)
    print(split, len(rows), "issue rows,", sum(r["label"] for r in rows), "secret", flush=True)
    with open(os.path.join(DS3, f"{split}.jsonl"), "w", encoding="utf-8") as f:
        for l in open(os.path.join(DS2, f"{split}.jsonl"), encoding="utf-8"):
            f.write(l)
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if split == "train":  # issue rows carry their hard label as the distillation target
        soft = np.load(os.path.join(DS2, "train.teacher.npy"))
        np.save(os.path.join(DS3, "train.teacher.npy"), np.concatenate([soft, np.array([r["label"] for r in rows], dtype=soft.dtype)]))
for name in ("extra.jsonl", "extra.teacher.npy", "test.jsonl"):
    shutil.copy(os.path.join(DS2, name), os.path.join(DS3, name))
