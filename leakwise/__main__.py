"""leakwise CLI.
  python -m leakwise PATH [PATH...]      scan files or directories
  python -m leakwise --staged            scan lines added in the staged git diff (pre-commit)
  --accurate                             use the larger ModernBERT model (GPU recommended)
Exit code 1 when a secret is found."""
import argparse, json, os, sys

from .scan import Scanner


def resolve_model(base: str, accurate: bool) -> str:
    """The model download holds the accurate model at its root and the fast model in fast/."""
    if not accurate and os.path.exists(os.path.join(base, "fast", "leakwise.json")):
        return os.path.join(base, "fast")
    return base


def main():
    ap = argparse.ArgumentParser(prog="leakwise")
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--staged", action="store_true", help="scan staged changes only")
    ap.add_argument("--model", default=os.environ.get("LEAKWISE_MODEL", "leakwise-model"))
    ap.add_argument("--accurate", action="store_true", help="larger ModernBERT model (needs leakwise[torch]; GPU recommended)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    sc = Scanner(resolve_model(a.model, a.accurate), a.threshold)
    hits = sc.scan_staged() if a.staged else [h for p in (a.paths or ["."]) for h in sc.scan_path(p)]
    if a.json:
        print(json.dumps(hits, indent=1))
    else:
        for h in hits:
            print(f"{h['path']}:{h['line']}  score {h['score']:.2f}  {h['text']}")
        print(f"{len(hits)} possible secret(s)" if hits else "no secrets found", file=sys.stderr)
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
