"""Train the fast character-level CNN on hard labels plus teacher soft labels, choose thresholds on validation,
and export ONNX. Input: the judged line (bytes, cut to LINE chars around the middle) + file hint.
usage: train_cnn.py DS2_DIR OUT_DIR
env: EPOCHS BS LR EMB FILT ALPHA"""
import json, math, os, sys, time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakwise.cnn import LINE, encode

DS, OUT = sys.argv[1:3]
E = lambda k, d: type(d)(os.environ.get(k, d))
EPOCHS, BS, LR, EMB, FILT, ALPHA = E("EPOCHS", 4), E("BS", 512), E("LR", 2e-3), E("EMB", 32), E("FILT", 96), E("ALPHA", 0.5)
POSW, SELECT, EXTRA = E("POSW", 1.0), E("SELECT", "f1"), E("EXTRA", 1)  # SELECT f1 | keep98: which epoch to keep
os.makedirs(OUT, exist_ok=True); torch.manual_seed(0); dev = "cuda"


class CharCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(257, EMB, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(EMB, FILT, k, padding=k // 2) for k in (3, 5, 9)])
        self.conv2 = nn.Conv1d(3 * FILT, FILT * 2, 5, padding=2)
        self.head = nn.Sequential(nn.Linear(FILT * 4, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        m = (x > 0).float().unsqueeze(1)
        h = self.emb(x).transpose(1, 2)
        h = torch.relu(torch.cat([c(h) for c in self.convs], 1))
        h = torch.relu(self.conv2(h)) * m
        mx = (h - (1 - m) * 1e4).amax(-1); mean = h.sum(-1) / m.sum(-1).clamp(min=1)
        return self.head(torch.cat([mx, mean], 1)).squeeze(-1)


def load(n):
    return [json.loads(l) for l in open(os.path.join(DS, n + ".jsonl"), encoding="utf-8")]


tr = load("train"); hard = np.array([r["label"] for r in tr], np.float32)
tgt = ALPHA * hard + (1 - ALPHA) * np.load(os.path.join(DS, "train.teacher.npy"))
X = [encode(r["text"]) for r in tr]
if EXTRA and os.path.exists(os.path.join(DS, "extra.teacher.npy")):
    ex = load("extra"); X += [encode(r["text"]) for r in ex]; tgt = np.r_[tgt, np.load(os.path.join(DS, "extra.teacher.npy"))]
X = np.stack(X); print("train rows", len(X), flush=True)
va = load("val"); Xv = np.stack([encode(r["text"]) for r in va]); yv = np.array([r["label"] for r in va]); w = np.array([r.get("w", 1.0) for r in va])

model = CharCNN().to(dev)
print("params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * math.ceil(len(X) / BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
Xt = torch.tensor(X); Tt = torch.tensor(tgt); rng = np.random.default_rng(0); t0 = time.time(); step = 0


def predict(A):
    model.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(A), 4096):
            out.append(torch.sigmoid(model(torch.tensor(A[k:k + 4096]).to(dev))).cpu().numpy())
    model.train(); return np.concatenate(out)


def report(p):
    best = (0, 0.5, 0, 0)
    for th in np.arange(0.02, 0.996, 0.005):
        f = p >= th; tp = (w * (f & (yv == 1))).sum(); fp = (w * (f & (yv == 0))).sum(); fn = (w * (~f & (yv == 1))).sum()
        pr = tp / max(tp + fp, 1e-9); rc = tp / max(tp + fn, 1e-9); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        if f1 > best[0]:
            best = (f1, float(th), pr, rc)
    keeps = {}
    for rec in (0.97, 0.98, 0.99, 0.995):
        th = float(np.quantile(p[yv == 1], 1 - rec)); keeps[rec] = (th, float((w * (p >= th)).sum() / w.sum()))
    return best, keeps


best_score, best_state = -1, None
for ep in range(EPOCHS):
    perm = rng.permutation(len(X))
    for k in range(0, len(perm), BS):
        idx = torch.tensor(perm[k:k + BS]); x = Xt[idx].to(dev); y = Tt[idx].to(dev)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y, pos_weight=torch.tensor(POSW, device=dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
    best, keeps = report(predict(Xv))
    print(f"epoch {ep} loss {loss.item():.4f} {step * BS / (time.time() - t0):.0f} rows/s  val F1 {best[0]:.4f} (p {best[2]:.3f} r {best[3]:.3f})  "
          + "  ".join(f"keep@{r} {v[1]:.1%}" for r, v in keeps.items()), flush=True)
    score = best[0] if SELECT == "f1" else -keeps[0.98][1]
    if score > best_score:
        best_score = score; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)

best, keeps = report(predict(Xv))
model.eval().cpu()
torch.onnx.export(model, torch.zeros((2, X.shape[1]), dtype=torch.long), os.path.join(OUT, "cnn.onnx"), input_names=["chars"],
                  output_names=["logit"], dynamic_axes={"chars": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17, dynamo=False)
json.dump({"cnn_threshold": round(best[1], 4), "cnn_val_f1": round(best[0], 4), "cnn_val_precision": round(best[2], 4),
           "cnn_val_recall": round(best[3], 4), "cnn_keep": {str(r): [round(t, 5), round(f, 4)] for r, (t, f) in keeps.items()},
           "cnn_line": LINE}, open(os.path.join(OUT, "cnn.json"), "w"), indent=1)
print("CNN_DONE", json.dumps({"f1": round(best[0], 4), "keeps": {str(r): round(f, 4) for r, (t, f) in keeps.items()}}), flush=True)
