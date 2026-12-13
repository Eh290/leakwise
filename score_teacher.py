"""Score student dataset rows with the teacher (ModernBERT) for distillation. Writes <name>.teacher.npy next to each file.
usage: score_teacher.py TEACHER_MODEL_DIR FILE.jsonl [FILE.jsonl ...]"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

M, FILES = sys.argv[1], sys.argv[2:]
BS, MAXLEN = int(os.environ.get("BS", "128")), int(os.environ.get("MAXLEN", "128"))
dev = "cuda"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForSequenceClassification.from_pretrained(M).to(dev).eval()
for f in FILES:
    texts = [json.loads(l)["teacher_text"] for l in open(f, encoding="utf-8")]
    order = np.argsort([len(t) for t in texts]); out = np.zeros(len(texts), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(order), BS):
            idx = order[k:k + BS]
            b = tok([texts[i] for i in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
            out[idx] = torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy()
            if k // BS % 200 == 0:
                done = k + len(idx); el = time.time() - t0
                print(f"{os.path.basename(f)} {done}/{len(texts)} {done / max(el, 1e-6):.0f}/s eta {(len(texts) - done) / max(done / max(el, 1e-6), 1e-6) / 60:.0f} min", flush=True)
    np.save(f[:-6] + ".teacher.npy", out)
    print("saved", f, flush=True)
print("TEACHER_DONE", flush=True)
