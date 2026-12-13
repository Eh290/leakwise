"""leakwise CLI.
  leakwise PATH [PATH...]          scan files or directories
  leakwise --staged                lines added in the staged git diff (pre-commit)
  leakwise --diff origin/main      lines added on this branch since it left origin/main (CI on pull requests)
  leakwise --history [GIT-LOG-ARGS] lines added by every commit (default: all branches)
Exit code 1 when a secret is found, 2 on a usage error."""
import argparse, fnmatch, hashlib, json, os, sys

from . import __version__
from .scan import Scanner

HF_REPO = "a290/leakwise-modernbert"
FAST_FILES = ["leakwise.json", "model.int8.onnx", "quick.npz", "tokenizer.json", "tokenizer_config.json"]
ACCURATE_FILES = ["leakwise.json", "config.json", "model.safetensors", "quick.npz", "tokenizer.json", "tokenizer_config.json"]


def resolve_model(base: str, accurate: bool) -> str:
    """The model download holds the accurate model at its root and the fast model in fast/."""
    if not accurate and os.path.exists(os.path.join(base, "fast", "leakwise.json")):
        return os.path.join(base, "fast")
    return base


def default_model_dir() -> str:
    root = os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
    return os.path.join(root, "leakwise", __version__)


def download(base: str, accurate: bool) -> None:
    """Fetch the model files from Hugging Face (fast: 38 MB; accurate adds 580 MB)."""
    import urllib.request
    want = [f"fast/{f}" for f in FAST_FILES] + (ACCURATE_FILES if accurate else [])
    for rel in want:
        dst = os.path.join(base, rel)
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"downloading {rel}", file=sys.stderr)
        # pinned to this release's tag, so an older install keeps the model it was tested with
        urllib.request.urlretrieve(f"https://huggingface.co/{HF_REPO}/resolve/v{__version__}/{rel}", dst + ".part")
        os.replace(dst + ".part", dst)


def find_model(arg: str | None, accurate: bool) -> str:
    base = arg or os.environ.get("LEAKWISE_MODEL")
    if base is None:
        base = "leakwise-model" if os.path.isdir("leakwise-model") else default_model_dir()
        need = os.path.join(base, "config.json" if accurate else "fast/leakwise.json")
        if not os.path.exists(need):
            download(base, accurate)
    return resolve_model(base, accurate)


def redact(text: str) -> str:
    """Hide the secret part of a line: quoted values and long non-word tokens keep only their first characters."""
    import re
    text = re.sub(r"([\"'`])([^\"'`]{4,})\1", lambda m: m.group(1) + m.group(2)[:2] + "****" + m.group(1), text)
    return re.sub(r"(?<![\w*])([A-Za-z0-9+/=_\-.~!@#$%^&]{12,})",
                  lambda m: m.group(1) if m.group(1).replace("_", "").isalpha() else m.group(1)[:4] + "****", text)


def fingerprint(h: dict) -> str:
    """Stable across line moves; holds no secret (hash of path and line text)."""
    return hashlib.sha256(f"{h['path']}\0{h['text'].strip()}".encode()).hexdigest()[:32]


def load_excludes(root: str, extra: list[str]) -> list[str]:
    pats = list(extra)
    f = os.path.join(root if os.path.isdir(root) else ".", ".leakwiseignore")
    if os.path.exists(f):
        pats += [l.strip() for l in open(f) if l.strip() and not l.startswith("#")]
    return pats


def excluded(path: str, pats: list[str]) -> bool:
    p = path.replace(os.sep, "/").lstrip("./")
    return any(fnmatch.fnmatch(p, x) or fnmatch.fnmatch(p, x.rstrip("/") + "/*") or fnmatch.fnmatch(os.path.basename(p), x)
               for x in pats)


def sarif(hits: list[dict]) -> dict:
    rules = sorted({h["type"] for h in hits})
    return {"version": "2.1.0", "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "runs": [{"tool": {"driver": {"name": "leakwise", "version": __version__,
                                          "informationUri": "https://github.com/Eh290/leakwise",
                                          "rules": [{"id": r, "shortDescription": {"text": f"Possible leaked credential ({r})"}}
                                                    for r in rules]}},
                      "results": [{"ruleId": h["type"], "level": "error",
                                   "message": {"text": f"Possible leaked credential ({h['type']}), score {h['score']:.2f}"},
                                   "partialFingerprints": {"leakwise/v1": fingerprint(h)},
                                   "locations": [{"physicalLocation": {"artifactLocation": {"uri": h["path"].replace(os.sep, "/")},
                                                                       "region": {"startLine": h["line"], "endLine": h["end_line"]}}}]}
                                  for h in hits]}]}


def main():
    ap = argparse.ArgumentParser(prog="leakwise", description="Find leaked credentials in code.")
    ap.add_argument("paths", nargs="*", help="files or directories (default: .)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="only lines added in the staged git diff")
    mode.add_argument("--diff", metavar="BASE", help="only lines added since this branch left BASE, e.g. origin/main")
    mode.add_argument("--history", action="store_true", help="lines added by every commit; extra paths are git log arguments")
    ap.add_argument("--accurate", action="store_true", help="larger ModernBERT model (needs leakwise[torch]; GPU recommended)")
    ap.add_argument("--model", help="model directory (default: $LEAKWISE_MODEL, ./leakwise-model, or downloaded to ~/.cache/leakwise)")
    ap.add_argument("--threshold", type=float, help="report lines scoring at least this (default: tuned value in the model)")
    ap.add_argument("--format", choices=["text", "json", "sarif"], default="text")
    ap.add_argument("--json", action="store_true", help="same as --format json")
    ap.add_argument("--output", "-o", help="write the report to this file")
    ap.add_argument("--show-secrets", action="store_true", help="print full lines instead of redacted ones")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB", help="skip paths matching GLOB (repeatable)")
    ap.add_argument("--baseline", metavar="FILE", help="ignore findings recorded in FILE")
    ap.add_argument("--write-baseline", metavar="FILE", help="record current findings in FILE and exit 0")
    ap.add_argument("--version", action="version", version=f"leakwise {__version__}")
    a = ap.parse_args()
    fmt = "json" if a.json else a.format

    sc = Scanner(find_model(a.model, a.accurate), a.threshold)
    if a.staged:
        hits = sc.scan_staged()
    elif a.diff:
        hits = sc.scan_diff(a.diff)
    elif a.history:
        hits = sc.scan_git_log(a.paths)
    else:
        hits = []
        for root in a.paths or ["."]:
            hits += sc.scan_path(root, exclude=load_excludes(root, a.exclude))
    if a.staged or a.diff or a.history:
        pats = load_excludes(".", a.exclude)
        hits = [h for h in hits if not excluded(h["path"], pats)]

    if a.write_baseline:
        json.dump({"leakwise": __version__, "fingerprints": sorted({fingerprint(h) for h in hits})},
                  open(a.write_baseline, "w"), indent=1)
        print(f"baseline: {len(hits)} finding(s) recorded in {a.write_baseline}", file=sys.stderr)
        sys.exit(0)
    if a.baseline:
        known = set(json.load(open(a.baseline))["fingerprints"])
        hits = [h for h in hits if fingerprint(h) not in known]
    if not a.show_secrets:
        for h in hits:
            h["text"] = redact(h["text"])

    out = open(a.output, "w") if a.output else sys.stdout
    if fmt == "json":
        json.dump(hits, out, indent=1); out.write("\n")
    elif fmt == "sarif":
        json.dump(sarif(hits), out, indent=1); out.write("\n")
    else:
        for h in hits:
            where = f"{h['commit'][:10]} " if "commit" in h else ""
            out.write(f"{where}{h['path']}:{h['line']}  {h['type']}  score {h['score']:.2f}  {h['text']}\n")
    print(f"{len(hits)} possible secret(s)" if hits else "no secrets found", file=sys.stderr)
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
