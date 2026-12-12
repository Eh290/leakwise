"""Scanner: candidate filter + ModernBERT classifier. Works on files, directories or staged git changes."""
import json, os, subprocess

from .candidates import is_candidate
from .features import make_text

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".tox", ".mypy_cache"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".tar", ".so", ".dll", ".exe", ".bin",
              ".woff", ".woff2", ".ttf", ".mp4", ".mp3", ".pyc", ".class", ".jar", ".gguf", ".safetensors", ".onnx"}


def block_end(lines: list[str], i: int) -> int:
    """For a flagged line that opens a multi-line key (PEM, PuTTY, JWK), the 0-based index of the block's last line."""
    head = lines[i]
    if "-----BEGIN" in head and "-----END" not in head:
        for j in range(i + 1, min(len(lines), i + 400)):
            if "-----END" in lines[j]:
                return j
    if "PuTTY-User-Key-File" in head:
        for j in range(i + 1, min(len(lines), i + 60)):
            if lines[j].startswith("Private-MAC") or lines[j].startswith("Private-Hash"):
                return j
    if '"kty"' in head or '"d"' in head:  # JWK: extend to the closing brace of the key object
        depth = head.count("{") - head.count("}")
        for j in range(i + 1, min(len(lines), i + 40)):
            depth += lines[j].count("{") - lines[j].count("}")
            if depth < 0 or (depth <= 0 and "}" in lines[j]):
                return j
    return i


class Scanner:
    def __init__(self, model_dir: str, threshold: float | None = None, batch_size: int = 32):
        # without PyTorch installed, use the int8 ONNX copy shipped in the model's onnx/ folder
        if not os.path.exists(os.path.join(model_dir, "model.int8.onnx")) and os.path.exists(os.path.join(model_dir, "onnx", "model.int8.onnx")):
            import importlib.util
            if importlib.util.find_spec("torch") is None:
                model_dir = os.path.join(model_dir, "onnx")
        cfg = json.load(open(os.path.join(model_dir, "leakwise.json")))
        self.threshold = threshold if threshold is not None else cfg["threshold"]
        self.max_length = cfg.get("max_length", 192)
        self.batch_size = batch_size
        self.quick = None
        if "quick_threshold" in cfg and os.path.exists(os.path.join(model_dir, "quick.npz")) and not os.environ.get("LEAKWISE_NO_QUICK"):
            from .quick import Quick
            self.quick = Quick(model_dir, cfg["quick_threshold"])
        onnx_path = next((os.path.join(model_dir, f) for f in ("model.int8.onnx", "model.onnx")
                          if os.path.exists(os.path.join(model_dir, f))), None)
        if onnx_path:  # CPU path: onnxruntime + tokenizers, no torch needed
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
            self.np = np
            so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("LEAKWISE_THREADS", min(os.cpu_count() or 4, 16)))
            self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
            self.tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
            self.tk.enable_truncation(self.max_length)
            self.tk.enable_padding(pad_id=self.tk.token_to_id("[PAD]") or 0)
            self.backend = "onnx"
        else:
            try:
                import torch
            except ImportError:
                raise SystemExit(f"no ONNX model in {model_dir} and PyTorch is not installed: point --model at the "
                                 "model's onnx/ folder or install leakwise[torch]")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            path = os.path.join(model_dir, "model") if os.path.isdir(os.path.join(model_dir, "model")) else model_dir
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
            if self.device == "cuda":  # fp32: fp16 was 5x slower for ModernBERT on a Turing card
                self.batch_size = max(self.batch_size, 128)
            self.backend = "torch"

    def score(self, texts: list[str]) -> list[float]:
        """Scores texts in length-sorted batches; identical texts are scored once."""
        uniq = list(dict.fromkeys(texts))
        order = sorted(range(len(uniq)), key=lambda k: len(uniq[k]))
        res = {}
        for i in range(0, len(order), self.batch_size):
            chunk = [uniq[k] for k in order[i:i + self.batch_size]]
            if self.backend == "onnx":
                enc = self.tk.encode_batch(chunk)
                ids = self.np.array([e.ids for e in enc], dtype=self.np.int64)
                mask = self.np.array([e.attention_mask for e in enc], dtype=self.np.int64)
                logits = self.sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0].astype("float32")
                e = self.np.exp(logits - logits.max(-1, keepdims=True))
                probs = (e[:, 1] / e.sum(-1)).tolist()
            else:
                with self.torch.no_grad():
                    b = self.tok(chunk, truncation=True, max_length=self.max_length, padding=True,
                                 return_tensors="pt").to(self.device)
                    probs = self.torch.softmax(self.model(**b).logits.float(), -1)[:, 1].tolist()
            res.update(zip(chunk, probs))
        return [res[t] for t in texts]

    def scan_many(self, items: list[tuple[str, list[str], set[int] | None]]) -> list[dict]:
        """items = (path, file lines, only these 0-based line indexes or None). One batched model pass for all files."""
        jobs = [(path, lines, i) for path, lines, only in items for i, l in enumerate(lines)
                if (only is None or i in only) and is_candidate(l)]
        if not jobs:
            return []
        texts = [make_text(path, lines, i) for path, lines, i in jobs]
        if self.quick is not None:
            k = self.quick.keep(texts)
            jobs = [j for j, ok in zip(jobs, k) if ok]; texts = [t for t, ok in zip(texts, k) if ok]
            if not jobs:
                return []
        probs = self.score(texts)
        hits = []
        for (path, lines, i), p in zip(jobs, probs):
            if p >= self.threshold:
                hits.append({"path": path, "line": i + 1, "end_line": block_end(lines, i) + 1, "score": round(p, 4),
                             "text": lines[i].strip()[:200]})
        return hits

    def scan_lines(self, path: str, lines: list[str], only: set[int] | None = None) -> list[dict]:
        return self.scan_many([(path, lines, only)])

    @staticmethod
    def read_lines(path: str) -> list[str] | None:
        if os.path.splitext(path)[1].lower() in BINARY_EXT or os.path.getsize(path) > 5_000_000:
            return None
        try:
            return open(path, encoding="utf-8", errors="strict").read().split("\n")
        except (UnicodeDecodeError, OSError):
            return None

    def scan_file(self, path: str) -> list[dict]:
        lines = self.read_lines(path)
        return self.scan_lines(path, lines) if lines is not None else []

    def scan_files(self, paths: list[str], chunk_lines: int = 200_000) -> list[dict]:
        """Batches candidates across files; reads files in chunks to bound memory."""
        hits, buf, n = [], [], 0
        for p in paths:
            lines = self.read_lines(p)
            if lines is None:
                continue
            buf.append((p, lines, None)); n += len(lines)
            if n >= chunk_lines:
                hits += self.scan_many(buf); buf, n = [], 0
        return hits + (self.scan_many(buf) if buf else [])

    def scan_path(self, root: str) -> list[dict]:
        if os.path.isfile(root):
            return self.scan_file(root)
        paths = []
        for d, dirs, fs in os.walk(root):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
            paths += [os.path.join(d, f) for f in fs]
        return self.scan_files(sorted(paths))

    def scan_staged(self) -> list[dict]:
        """Only lines added in the staged diff are judged (with their real neighbours as context)."""
        diff = subprocess.run(["git", "diff", "--cached", "-U0", "--no-color"], capture_output=True, text=True).stdout
        added, cur = {}, None
        for l in diff.split("\n"):
            if l.startswith("+++ "):
                cur = l[6:] if l.startswith("+++ b/") else None
            elif l.startswith("@@") and cur:
                start = int(l.split("+")[1].split(" ")[0].split(",")[0])
                n = int(l.split("+")[1].split(" ")[0].split(",")[1]) if "," in l.split("+")[1].split(" ")[0] else 1
                added.setdefault(cur, set()).update(range(start - 1, start - 1 + n))
        hits = []
        for path, lines in added.items():
            blob = subprocess.run(["git", "show", f":{path}"], capture_output=True, text=True, errors="replace")
            if blob.returncode == 0:
                hits += self.scan_lines(path, blob.stdout.split("\n"), only=lines)
        return hits
