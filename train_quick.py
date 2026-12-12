"""Stage 1.5: a character n-gram logistic regression that drops obvious non-secrets before the transformer.
Its threshold keeps a target share of real secrets on the validation split (default 99.5%).
usage: train_quick.py DATA_DIR RUN_DIR [target_recall]"""
import json, os, sys, time

import numpy as np
from sklearn.linear_model import SGDClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.quick import focus, vectorizer

DATA, RUN = sys.argv[1], sys.argv[2]
TARGET = float(sys.argv[3]) if len(sys.argv) > 3 else 0.995


def load(n):
    return [json.loads(l) for l in open(os.path.join(DATA, n + ".jsonl"), encoding="utf-8")]


tr, va = load("train"), load("val")
vec = vectorizer()
t = time.time()
clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, class_weight={0: 1, 1: 3}, random_state=7)
clf.fit(vec.transform([focus(r["text"]) for r in tr]), np.array([r["label"] for r in tr]))
p = clf.predict_proba(vec.transform([focus(r["text"]) for r in va]))[:, 1]
y = np.array([r["label"] for r in va]); w = np.array([r.get("w", 1.0) for r in va])
th = float(np.quantile(p[y == 1], 1 - TARGET))
keep = float((w * (p >= th)).sum() / w.sum())
np.savez_compressed(os.path.join(RUN, "quick.npz"), coef=clf.coef_[0].astype(np.float32), intercept=np.float32(clf.intercept_[0]))
cfg_path = os.path.join(RUN, "leakwise.json")
cfg = json.load(open(cfg_path))
cfg.update({"quick_threshold": round(th, 6), "quick_val_recall": TARGET, "quick_val_keep": round(keep, 4)})
json.dump(cfg, open(cfg_path, "w"), indent=1)
print(f"quick filter: threshold {th:.5f} keeps {keep:.1%} of candidates at {TARGET:.1%} validation recall ({time.time() - t:.0f} s)")
