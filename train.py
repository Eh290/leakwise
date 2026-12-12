"""Fine-tune ModernBERT-base as a secret / not-secret line classifier (plain PyTorch loop, fits an 8 GB card).
usage: train.py DATA_DIR BASE_MODEL OUT_DIR [epochs]
env: BS (16), MAXLEN (128), LR (3e-5), PREC (fp32 | bf16 | fp16)
The threshold is chosen on the validation split only (best F1, unlabelled negatives weighted back to real density)."""
import json, math, os, random, sys, time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA, BASE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
EPOCHS = float(sys.argv[4]) if len(sys.argv) > 4 else 1
BS, MAXLEN, LR = int(os.environ.get("BS", 16)), int(os.environ.get("MAXLEN", 128)), float(os.environ.get("LR", 3e-5))
PREC = os.environ.get("PREC", "fp32")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(7); random.seed(7)


def load(name):
    return [json.loads(l) for l in open(os.path.join(DATA, f"{name}.jsonl"), encoding="utf-8")]


train, val = load("train"), load("val")
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = math.ceil(len(train) / BS * EPOCHS); warm = int(0.06 * steps)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * max(0.0, (steps - s) / max(1, steps - warm)))
amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(PREC)
scaler = torch.amp.GradScaler(enabled=PREC == "fp16")


def batch(rows):
    b = tok([r["text"] for r in rows], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
    return b, torch.tensor([r["label"] for r in rows], device=dev)


model.train(); step = 0; t0 = time.time(); run = 0.0
while step < steps:
    order = list(range(len(train))); random.shuffle(order)
    for i in range(0, len(order), BS):
        if step >= steps:
            break
        b, y = batch([train[j] for j in order[i:i + BS]])
        with torch.autocast(dev, dtype=amp, enabled=amp is not None):
            loss = torch.nn.functional.cross_entropy(model(**b).logits.float(), y)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1; run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 200 == 0:
            el = time.time() - t0
            print(f"step {step}/{steps} loss {run:.4f} {step * BS / el:.1f} samples/s eta {(steps - step) * el / step / 60:.0f} min", flush=True)

model.eval(); probs = []
with torch.no_grad():
    for i in range(0, len(val), 64):
        b, _ = batch(val[i:i + 64])
        with torch.autocast(dev, dtype=amp, enabled=amp is not None):
            probs += torch.softmax(model(**b).logits.float(), -1)[:, 1].tolist()
y = np.array([r["label"] for r in val]); p = np.array(probs); w = np.array([r.get("w", 1.0) for r in val])
best = (0.0, 0.5, 0.0, 0.0)
for th in np.arange(0.05, 0.996, 0.005):
    tp = ((p >= th) & (y == 1)).sum(); fp = (w * ((p >= th) & (y == 0))).sum(); fn = ((p < th) & (y == 1)).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    if f1 > best[0]:
        best = (float(f1), float(th), float(tp / max(1, tp + fp)), float(tp / max(1, tp + fn)))
os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
model.save_pretrained(os.path.join(OUT, "model")); tok.save_pretrained(os.path.join(OUT, "model"))
json.dump({"threshold": round(best[1], 3), "val_f1": round(best[0], 4), "val_precision": round(best[2], 4), "val_recall": round(best[3], 4),
           "max_length": MAXLEN, "base": os.path.basename(BASE.rstrip("/\\")), "epochs": EPOCHS, "batch_size": BS, "lr": LR,
           "precision_mode": PREC, "train_rows": len(train), "val_rows": len(val)},
          open(os.path.join(OUT, "leakwise.json"), "w"), indent=1)
np.save(os.path.join(OUT, "val_probs.npy"), p)
print("val F1 %.4f at threshold %.3f (precision %.4f recall %.4f)" % best, flush=True)
