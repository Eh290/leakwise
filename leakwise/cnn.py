"""Fast character-level CNN stage: byte encoding shared by training and scanning, and an onnxruntime scorer."""
import os

import numpy as np

LINE = 160  # chars of the judged line
HINT = 24   # chars of file hint
WIDTH = LINE + 1 + HINT


def encode(student_text: str) -> np.ndarray:
    """student_text = judged line, then file hint, then neighbours (see features.student_text)."""
    parts = student_text.split("\n")
    line, hint = parts[0], (parts[1] if len(parts) > 1 else "")
    if len(line) > LINE:
        s = (len(line) - LINE) // 2
        line = line[s:s + LINE]
    b = np.zeros(WIDTH, dtype=np.int64)
    lb = np.frombuffer(line.encode("utf-8", "replace")[:LINE], dtype=np.uint8)
    b[:len(lb)] = lb.astype(np.int64) + 1
    hb = np.frombuffer(hint.encode("utf-8", "replace")[:HINT], dtype=np.uint8)
    b[LINE] = 256; b[LINE + 1:LINE + 1 + len(hb)] = hb.astype(np.int64) + 1
    return b


class CNN:
    def __init__(self, model_dir: str, threads: int):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(os.path.join(model_dir, "cnn.onnx"), so, providers=["CPUExecutionProvider"])

    def score(self, texts: list[str], batch: int = 2048) -> np.ndarray:
        out = []
        for k in range(0, len(texts), batch):
            x = np.stack([encode(t) for t in texts[k:k + batch]])
            out.append(1 / (1 + np.exp(-self.sess.run(["logit"], {"chars": x})[0])))
        return np.concatenate(out) if out else np.zeros(0)
