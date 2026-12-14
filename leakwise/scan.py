"""Scanner: candidate filter + ModernBERT classifier. Works on files, directories or staged git changes."""
import json, os, subprocess

from .candidates import PREFIXES, candidate_lines
from .features import make_text, student_text

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".tox", ".mypy_cache"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".tar", ".so", ".dll", ".exe", ".bin",
              ".woff", ".woff2", ".ttf", ".mp4", ".mp3", ".pyc", ".class", ".jar", ".gguf", ".safetensors", ".onnx"}


IGNORE_MARKERS = ("leakwise:ignore", "gitleaks:allow", "pragma: allowlist secret", "nosec")


def ignored(line: str) -> bool:
    """Inline opt-out on the line itself, e.g. `# leakwise:ignore` (gitleaks and detect-secrets markers also work)."""
    low = line.lower()
    return any(m in low for m in IGNORE_MARKERS)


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


def read_lines(path: str) -> list[str] | None:
    if os.path.splitext(path)[1].lower() in BINARY_EXT or os.path.getsize(path) > 5_000_000:
        return None
    try:
        return open(path, encoding="utf-8", errors="strict").read().split("\n")
    except (UnicodeDecodeError, OSError):
        return None


def _prep(items, strict, input_fmt, quick) -> list[tuple]:
    """Candidate filter, model text and quick stage for in-memory files. quick = a Quick object or None."""
    fmt = student_text if input_fmt == "student" else make_text
    jobs = [(path, lines, i) for path, lines, only in items for i in candidate_lines(lines, strict)
            if (only is None or i in only) and not ignored(lines[i])]
    texts = [fmt(path, lines, i) for path, lines, i in jobs]
    if quick is not None and jobs:
        # lines with a known key format always reach the model; the quick stage only thins out the rest
        k = [ok or bool(PREFIXES.search(lines[i])) for ok, (path, lines, i) in zip(quick.keep(texts), jobs)]
        jobs = [j for j, ok in zip(jobs, k) if ok]; texts = [t for t, ok in zip(texts, k) if ok]
    return [(path, i, t, block_end(lines, i), lines[i].strip()[:200]) for (path, lines, i), t in zip(jobs, texts)]


_QUICK = {}


def _prep_paths(paths, strict, input_fmt, quick) -> list[tuple]:
    """Worker: read files and run _prep. quick = (model_dir, threshold) or None."""
    q = None
    if quick is not None:
        if quick not in _QUICK:
            from .quick import Quick
            _QUICK[quick] = Quick(*quick)
        q = _QUICK[quick]
    items = [(p, L, None) for p in paths if (L := read_lines(p)) is not None]
    return _prep(items, strict, input_fmt, q)


def _shape(line: str) -> str:
    """Rough type for findings no provider rule names."""
    low = line.lower()
    if "-----begin" in low or "putty-user-key" in low:
        return "private-key"
    if "://" in low and "@" in low:
        return "url-credentials"
    for word, name in (("pass", "password"), ("pwd", "password"), ("secret", "secret"), ("token", "token"), ("key", "key")):
        if word in low:
            return name
    return "generic"


PROSE = {".md", ".markdown", ".txt", ".rst", ".adoc", ".textile", ".org"}


def is_prose(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in PROSE


class Scanner:
    def __init__(self, model_dir: str, threshold: float | None = None, batch_size: int = 32):
        cfg = json.load(open(os.path.join(model_dir, "leakwise.json")))
        self.threshold = threshold if threshold is not None else cfg["threshold"]
        # prose (Markdown, plain text, issue reports) has its own threshold when the model was tuned for one
        self.prose_threshold = threshold if threshold is not None else cfg.get("threshold_prose", self.threshold)
        self.max_length = cfg.get("max_length", 192)
        self.input = cfg.get("input", "teacher")
        self.strict = bool(cfg.get("strict_filter", False))
        self.model_dir = model_dir
        self.quick_threshold = cfg.get("quick_threshold")
        self.batch_size = batch_size
        self.timing = {}  # seconds per stage (prep: filter + quick stage; model), lines the model scored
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
            # several small sessions side by side scale better on many cores than one wide session
            cores = os.cpu_count() or 4
            # measured on 8 cores, lines from a real scan: 8 sessions x 1 thread 265 lines/s, 2 x 4 209, 1 x 8 157
            n = int(os.environ.get("LEAKWISE_SESSIONS", max(1, min(cores, 16))))
            threads = int(os.environ.get("LEAKWISE_THREADS", max(1, min(cores, 16) // n)))
            if n > 1:  # each session tokenizes its own batch; the tokenizer's thread pool only adds contention
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            so = ort.SessionOptions(); so.intra_op_num_threads = threads
            self.sessions = [ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"]) for _ in range(n)]
            self.sess = self.sessions[0]
            self.batch_size = int(os.environ.get("LEAKWISE_BATCH", batch_size))
            self.tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
            self.tk.enable_truncation(self.max_length)
            self.tk.enable_padding(pad_id=self.tk.token_to_id("[PAD]") or 0)
            self.backend = "onnx"
        else:
            try:
                import torch
            except ImportError:
                raise SystemExit("the accurate model needs PyTorch: pip install \"leakwise[torch]\", or drop --accurate")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            path = os.path.join(model_dir, "model") if os.path.isdir(os.path.join(model_dir, "model")) else model_dir
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
            if self.device == "cuda":  # fp32: fp16 was 5x slower for ModernBERT on a Turing card
                self.batch_size = max(self.batch_size, 128)
            self.backend = "torch"

    def _onnx_batch(self, sess, chunk: list[str]) -> list[float]:
        enc = self.tk.encode_batch(chunk)
        ids = self.np.array([e.ids for e in enc], dtype=self.np.int64)
        mask = self.np.array([e.attention_mask for e in enc], dtype=self.np.int64)
        logits = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0].astype("float32")
        e = self.np.exp(logits - logits.max(-1, keepdims=True))
        return (e[:, 1] / e.sum(-1)).tolist()

    def score(self, texts: list[str]) -> list[float]:
        """Scores texts in length-sorted batches; identical texts are scored once."""
        uniq = list(dict.fromkeys(texts))
        order = sorted(range(len(uniq)), key=lambda k: len(uniq[k]))
        res = {}
        if self.backend == "onnx":
            chunks = [[uniq[k] for k in order[i:i + self.batch_size]] for i in range(0, len(order), self.batch_size)]
            if len(self.sessions) > 1 and len(chunks) > 1:
                from concurrent.futures import ThreadPoolExecutor  # onnxruntime releases the GIL while it runs
                with ThreadPoolExecutor(len(self.sessions)) as ex:
                    parts = list(ex.map(lambda a: self._onnx_batch(self.sessions[a[0] % len(self.sessions)], a[1]), enumerate(chunks)))
            else:
                parts = [self._onnx_batch(self.sess, c) for c in chunks]
            for c, p in zip(chunks, parts):
                res.update(zip(c, p))
            return [res[t] for t in texts]
        for i in range(0, len(order), self.batch_size):
            chunk = [uniq[k] for k in order[i:i + self.batch_size]]
            with self.torch.no_grad():
                b = self.tok(chunk, truncation=True, max_length=self.max_length, padding=True,
                             return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**b).logits.float(), -1)[:, 1].tolist()
            res.update(zip(chunk, probs))
        return [res[t] for t in texts]

    def scan_many(self, items: list[tuple[str, list[str], set[int] | None]]) -> list[dict]:
        """items = (path, file lines, only these 0-based line indexes or None). One batched model pass for all files."""
        return self._judge(_prep(items, self.strict, self.input, self.quick))

    def _judge(self, kept: list[tuple]) -> list[dict]:
        """kept = (path, 0-based line, model text, 0-based block end, line text) from _prep."""
        if not kept:
            return []
        import time
        t = time.time()
        probs = self.score([k[2] for k in kept])
        self.timing["model"] = self.timing.get("model", 0) + time.time() - t
        self.timing["lines_scored"] = self.timing.get("lines_scored", 0) + len(kept)
        hits = [{"path": path, "line": i + 1, "end_line": end + 1, "score": round(p, 4), "type": "generic", "text": shown}
                for (path, i, _, end, shown), p in zip(kept, probs)
                if p >= (self.prose_threshold if is_prose(path) else self.threshold)]
        if hits:
            from .rules import Rules
            rules = Rules()
            for h in hits:
                h["type"] = rules.find(h["path"], [h["text"]]).get(0) or _shape(h["text"])
        return hits

    def scan_lines(self, path: str, lines: list[str], only: set[int] | None = None) -> list[dict]:
        return self.scan_many([(path, lines, only)])

    @staticmethod
    def read_lines(path: str) -> list[str] | None:
        return read_lines(path)

    def scan_file(self, path: str) -> list[dict]:
        lines = self.read_lines(path)
        return self.scan_lines(path, lines) if lines is not None else []

    def scan_files(self, paths: list[str], workers: int | None = None) -> list[dict]:
        """Filter, text building and the quick stage run in parallel worker processes (they read the files
        themselves); the model then scores every surviving line in one batched pass."""
        workers = workers or int(os.environ.get("LEAKWISE_WORKERS", min(os.cpu_count() or 1, 16)))
        quick = (self.model_dir, self.quick_threshold) if self.quick is not None else None
        import time
        t = time.time()
        if workers <= 1 or len(paths) < 50:
            kept = _prep_paths(paths, self.strict, self.input, quick)
        else:
            from concurrent.futures import ProcessPoolExecutor
            chunks = [paths[k::workers * 4] for k in range(workers * 4)]
            with ProcessPoolExecutor(workers) as ex:
                kept = [x for part in ex.map(_prep_paths, chunks, [self.strict] * len(chunks), [self.input] * len(chunks),
                                             [quick] * len(chunks)) for x in part]
        self.timing["prep"] = self.timing.get("prep", 0) + time.time() - t
        return self._judge(kept)

    def scan_path(self, root: str, exclude: list[str] | None = None) -> list[dict]:
        if os.path.isfile(root):
            return self.scan_file(root)
        from fnmatch import fnmatch
        pats = exclude or []

        def skip(rel):
            return any(fnmatch(rel, x) or fnmatch(rel, x.rstrip("/") + "/*") or fnmatch(os.path.basename(rel), x) for x in pats)
        paths = []
        for d, dirs, fs in os.walk(root):
            reld = os.path.relpath(d, root).replace(os.sep, "/")
            reld = "" if reld == "." else reld + "/"
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not skip(reld + x)]
            paths += [os.path.join(d, f) for f in fs if not skip(reld + f)]
        return self.scan_files(sorted(paths))

    def scan_added(self, chunks: list[tuple[str, str, list[tuple[int, str]]]]) -> list[dict]:
        """chunks = (label, path, [(real line number, added text)]). Each chunk's added lines are judged as a small file;
        findings carry the real line number and the label (e.g. a commit id)."""
        items, back = [], {}
        for k, (label, path, added) in enumerate(chunks):
            key = f"{k}\0{path}"
            items.append((key, [t for _, t in added], None)); back[key] = (label, path, [n for n, _ in added])
        hits = []
        for h in self.scan_many(items):
            label, path, nums = back[h["path"]]
            h.update(path=path, line=nums[h["line"] - 1], end_line=nums[min(h["end_line"], len(nums)) - 1])
            if label:
                h["commit"] = label
            hits.append(h)
        return hits

    def scan_git_log(self, args: list[str]) -> list[dict]:
        """Lines added by each commit in `git log <args>` (default: all history). A secret added once and kept is
        reported once, at the commit that introduced it."""
        out = subprocess.run(["git", "log", "-p", "-U0", "--no-color", "--no-renames", "--format=%x00%H"] + (args or ["--all"]),
                             capture_output=True, text=True, errors="replace")
        if out.returncode != 0:
            raise SystemExit(out.stderr.strip())
        chunks, commit, path, ln, cur, prev = [], None, None, 0, None, ""
        for l in out.stdout.split("\n"):
            hdr, prev = prev.startswith("--- ") and l.startswith("+++ "), l
            if l.startswith("\0"):
                commit = l[1:]; path = None
            elif hdr:
                path = l[6:] if l.startswith("+++ b/") else None
                cur = (commit, path, []); chunks.append(cur)
            elif l.startswith("@@") and path:
                ln = int(l.split("+")[1].split(" ")[0].split(",")[0])
            elif l.startswith("+") and path:
                cur[2].append((ln, l[1:])); ln += 1
        hits = self.scan_added([c for c in chunks if c[2]])
        first = {}
        for h in hits:  # git log is newest first: the last one seen is the commit that introduced the line
            first[(h["path"], h["text"])] = h
        return list(first.values())

    def scan_diff(self, base: str) -> list[dict]:
        """Lines added on this branch since it left `base` (e.g. origin/main), judged with their real neighbours."""
        diff = subprocess.run(["git", "diff", "-U0", "--no-color", f"{base}...HEAD"], capture_output=True, text=True, errors="replace")
        if diff.returncode != 0:
            raise SystemExit(diff.stderr.strip())
        return self._scan_diff_text(diff.stdout, lambda p: subprocess.run(["git", "show", f"HEAD:{p}"], capture_output=True,
                                                                           text=True, errors="replace"))

    def _scan_diff_text(self, diff: str, show) -> list[dict]:
        added, cur, prev = {}, None, ""
        for l in diff.split("\n"):
            hdr, prev = prev.startswith("--- ") and l.startswith("+++ "), l
            if hdr:
                cur = l[6:] if l.startswith("+++ b/") else None
            elif l.startswith("@@") and cur:
                spec = l.split("+")[1].split(" ")[0]
                start, n = (int(x) for x in spec.split(",")) if "," in spec else (int(spec), 1)
                added.setdefault(cur, set()).update(range(start - 1, start - 1 + n))
        items = []
        for path, only in added.items():
            blob = show(path)
            if blob.returncode == 0:
                items.append((path, blob.stdout.split("\n"), only))
        return self.scan_many(items)

    def scan_staged(self) -> list[dict]:
        """Only lines added in the staged diff are judged (with their real neighbours as context)."""
        diff = subprocess.run(["git", "diff", "--cached", "-U0", "--no-color"], capture_output=True, text=True, errors="replace").stdout
        return self._scan_diff_text(diff, lambda p: subprocess.run(["git", "show", f":{p}"], capture_output=True, text=True,
                                                                    errors="replace"))
