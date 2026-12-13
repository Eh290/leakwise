"""Train the fast model: a small ModernBERT-architecture encoder trained from scratch, on hard labels plus the
teacher's soft labels (distillation). Threshold is chosen on the validation split only.
usage: train_student.py DS2_DIR TOKENIZER_DIR OUT_DIR
env: HID LAYERS HEADS INTER MAXLEN EPOCHS BS LR ALPHA (weight of hard labels; rest is teacher) DISTILL=0/1"""
import json, math, os, sys, time

import numpy as np
import torch
from transformers import AutoTokenizer, ModernBertConfig, ModernBertForSequenceClassification

DS, TOK, OUT = sys.argv[1:4]
E = lambda k, d: type(d)(os.environ.get(k, d))
HID, LAYERS, HEADS, INTER, MAXLEN = E("HID", 192), E("LAYERS", 4), E("HEADS", 3), E("INTER", 384), E("MAXLEN", 64)
EPOCHS, BS, LR, ALPHA, DISTILL = E("EPOCHS", 3), E("BS", 128), E("LR", 1e-3), E("ALPHA", 0.5), E("DISTILL", 1)
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); dev = "cuda"


def load(name):
    p = os.path.join(DS, name + ".jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


train = load("train"); val = load("val")
soft = np.load(os.path.join(DS, "train.teacher.npy")) if DISTILL else None
texts = [r["text"] for r in train]; hard = np.array([r["label"] for r in train], dtype=np.float32)
tgt = ALPHA * hard + (1 - ALPHA) * soft if DISTILL else hard
if DISTILL and os.path.exists(os.path.join(DS, "extra.teacher.npy")):
    extra = load("extra"); texts += [r["text"] for r in extra]
    tgt = np.concatenate([tgt, np.load(os.path.join(DS, "extra.teacher.npy"))])
print(f"train rows {len(texts)}  distill {DISTILL}", flush=True)

INIT = os.environ.get("INIT", "")  # pretrained small encoder to start from; empty = from scratch
tok = AutoTokenizer.from_pretrained(INIT or TOK)
if INIT:
    model = ModernBertForSequenceClassification.from_pretrained(INIT, num_labels=2, classifier_pooling="mean").to(dev)
else:
    cfg = ModernBertConfig(vocab_size=len(tok), hidden_size=HID, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                           intermediate_size=INTER, max_position_embeddings=max(128, MAXLEN), num_labels=2,
                           pad_token_id=tok.pad_token_id, bos_token_id=tok.cls_token_id, eos_token_id=tok.sep_token_id,
                           cls_token_id=tok.cls_token_id, sep_token_id=tok.sep_token_id, global_attn_every_n_layers=1,
                           local_attention=MAXLEN * 2, classifier_pooling="mean")
    model = ModernBertForSequenceClassification(cfg).to(dev)
print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
enc = tok(texts, truncation=True, max_length=MAXLEN)["input_ids"]
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * math.ceil(len(enc) / BS); warm = int(0.05 * steps)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))


def batch(ids):
    m = max(len(x) for x in ids)
    a = torch.full((len(ids), m), tok.pad_token_id); msk = torch.zeros((len(ids), m), dtype=torch.long)
    for k, x in enumerate(ids):
        a[k, :len(x)] = torch.tensor(x); msk[k, :len(x)] = 1
    return a.to(dev), msk.to(dev)


rng = np.random.default_rng(0); step = 0; t0 = time.time()
for ep in range(EPOCHS):
    model.train(); perm = rng.permutation(len(enc))
    for k in range(0, len(perm), BS):
        idx = perm[k:k + BS]; a, m = batch([enc[i] for i in idx])
        y = torch.tensor(tgt[idx], device=dev)
        logp = torch.log_softmax(model(input_ids=a, attention_mask=m).logits.float(), -1)
        loss = -(y * logp[:, 1] + (1 - y) * logp[:, 0]).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
        if step % 500 == 0:
            print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {step * BS / (time.time() - t0):.0f} rows/s", flush=True)

model.eval(); venc = tok([r["text"] for r in val], truncation=True, max_length=MAXLEN)["input_ids"]
order = np.argsort([len(x) for x in venc]); p = np.zeros(len(venc))
with torch.no_grad():
    for k in range(0, len(order), 512):
        idx = order[k:k + 512]; a, m = batch([venc[i] for i in idx])
        p[idx] = torch.softmax(model(input_ids=a, attention_mask=m).logits.float(), -1)[:, 1].cpu().numpy()
y = np.array([r["label"] for r in val]); w = np.array([r.get("w", 1.0) for r in val]); best = (0, 0.5, 0, 0)
for th in np.arange(0.05, 0.996, 0.005):
    f = p >= th; tp = (w * (f & (y == 1))).sum(); fp = (w * (f & (y == 0))).sum(); fn = (w * (~f & (y == 1))).sum()
    pr = tp / max(tp + fp, 1e-9); rc = tp / max(tp + fn, 1e-9); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    if f1 > best[0]:
        best = (f1, float(th), pr, rc)
model.save_pretrained(os.path.join(OUT, "model")); tok.save_pretrained(os.path.join(OUT, "model"))
json.dump({"threshold": round(best[1], 3), "val_f1": round(best[0], 4), "val_precision": round(best[2], 4), "val_recall": round(best[3], 4),
           "max_length": MAXLEN, "input": "student", "base": os.path.basename(INIT.rstrip("/\\")) or f"ModernBERT-arch {LAYERS}x{HID} from scratch", "epochs": EPOCHS,
           "distill": DISTILL, "alpha": ALPHA, "train_rows": len(enc)}, open(os.path.join(OUT, "leakwise.json"), "w"), indent=1)
print("val F1 %.4f at threshold %.3f (precision %.4f recall %.4f)" % best, flush=True)
print("STUDENT_DONE", flush=True)
