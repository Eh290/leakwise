"""Write the results tables (markdown) from score_report.py output, so README and model card numbers are never typed by hand.
usage: make_report.py RUN_DIR SCORE_REPORT_JSON TIMES_JSON [TIMES_JSON ...] > results.md
TIMES_JSON are benchmark.py outputs; they supply each scanner's wall time."""
import json, os, sys

RUN, REP, TIMES = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(os.path.join(RUN, "leakwise.json")))
rep = json.load(open(REP))
secs = {r["tool"]: r["seconds"] for t in TIMES for r in json.load(open(t))["results"]}
LABEL = {"leakwise (torch": "leakwise accurate (ModernBERT, T600 GPU)", "leakwise (onnx": "leakwise fast (32M model, CPU)"}


def label(n):
    return next((v for k, v in LABEL.items() if n.startswith(k)), n)


order = sorted(rep["tools"], key=lambda n: (not n.startswith("leakwise"), "CredSweeper" in n, -rep["tools"][n]["secret"]["F1"]))


def table(kind, unit):
    print("| Scanner | Precision | Recall | F1 (95% CI) | Time |")
    print("|---|---|---|---|---|")
    for n in order:
        m = rep["tools"][n][kind]
        lo, hi = m["F1_ci95"]
        print(f"| {label(n)} | {m['precision']:.3f} | {m['recall']:.3f} | **{m['F1']:.3f}** ({lo:.2f}-{hi:.2f}) | {secs.get(n, 0):.0f} s |")


print(f"Held-out test set: {rep['test_repos']} repositories not used in training, {rep['secrets']:,} labelled secrets. "
      f"Each secret counts once; 95% intervals from {rep['bootstrap']:,} repository-level bootstrap resamples.\n")
table("secret", "Secrets")
line = ", ".join(f"{label(n)} {rep['tools'][n]['line']['F1']:.3f}" for n in order)
print(f"\nPer-line F1 (CredData's rule, every line of a key block counts): {line}.")

