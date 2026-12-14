"""leakwise benchmark for kmnx-hub bench jobs (run by the hub's bench recipe; settings in KMNX_BENCH).

tune: builds a fast-mode scanner from an encoder job's output (onnx/ + encoder.json): trains the quick stage on the
  job's training dataset, then picks the quick and model thresholds that maximise the mean F1 over the validation
  scan sets (params.datasets). Writes the scanner folder (what `leakwise --model` loads) to the output folder.
test: scans every set (the job's dataset and params.datasets) with leakwise and with params.tools (gitleaks,
  betterleaks, ...; live verification off for all), scores each with 95% bootstrap intervals. leakwise's scores are
  named bench.<set>.<measure>; other tools' tools.<set>.<tool>.<measure>.
Writes result.json ({"evals", "report"}) to the output folder."""
import json, os, shutil, sys, tempfile, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchkit import ScanSet

B = json.loads(os.environ["KMNX_BENCH"])
P, OUT, MODEL = B["params"], B["output"], B["model_path"]
os.makedirs(OUT, exist_ok=True)


def say(**kw):
    print("KMNX " + json.dumps(kw), flush=True)


def log(msg):
    say(log=msg + "\n")


def short(i):
    return i.split("@")[0].removeprefix(P["project"] + "-").replace(".", "_")


def scannable(path, text):
    from leakwise.scan import BINARY_EXT
    return os.path.splitext(path)[1].lower() not in BINARY_EXT and len(text.encode("utf-8")) <= 5_000_000


def train_quick(path, dst):
    from sklearn.linear_model import SGDClassifier
    from leakwise.quick import features, focus
    t = time.time()
    rows = []
    for r in map(json.loads, open(path, encoding="utf-8")):
        if r.get("label") is None and P.get("quick_extra") and r.get("target") is not None:
            r["label"] = int(r["target"] >= 0.5)  # teacher-scored rows: the teacher's call as the label
        if r.get("label") is not None:
            rows.append(r)
    fmt = int(P.get("quick_format", 1))
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, class_weight={0: 1, 1: 3}, random_state=7)
    clf.fit(features([focus(r["text"]) for r in rows], fmt), np.array([int(r["label"]) for r in rows]))
    np.savez_compressed(os.path.join(dst, "quick.npz"), coef=clf.coef_[0].astype(np.float32), intercept=np.float32(clf.intercept_[0]),
                        format=np.int32(fmt))
    log(f"quick stage trained on {len(rows):,} labelled rows in {time.time() - t:.0f}s")


def build_scanner(dst):
    """Scanner folder from an encoder job's output, or a copy of an existing scanner folder."""
    if os.path.exists(os.path.join(MODEL, "leakwise.json")):
        for f in os.listdir(MODEL):
            if os.path.isfile(os.path.join(MODEL, f)):
                shutil.copy(os.path.join(MODEL, f), dst)
        return json.load(open(os.path.join(dst, "leakwise.json")))
    enc = json.load(open(os.path.join(MODEL, "encoder.json")))
    src = os.path.join(MODEL, "onnx")
    for f in ("model.int8.onnx", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), dst)
    train_quick(B["train_dataset"], dst)
    cfg = {"mode": "fast", "base": enc.get("base", ""), "input": "student", "max_length": enc["max_length"],
           "threshold": enc["threshold"], "quick_threshold": 0.0, "strict_filter": True, "val_line_f1": enc.get("val_f1")}
    json.dump(cfg, open(os.path.join(dst, "leakwise.json"), "w"), indent=1)
    return cfg


def tune():
    from leakwise.candidates import PREFIXES, candidate_lines
    from leakwise.features import student_text
    from leakwise.quick import Quick, focus
    from leakwise.scan import Scanner, block_end, ignored, is_prose
    cfg = build_scanner(OUT)
    sets = [ScanSet.load(short(i), p) for i, p in B["datasets"].items()]
    if not sets:
        raise SystemExit("tune needs validation scan sets in params.datasets")
    jobs = [(k, r["path"], L, i) for k, s in enumerate(sets) for r in s.rows if scannable(r["path"], r["text"])
            for L in [r["text"].split("\n")] for i in candidate_lines(L, strict=True) if not ignored(L[i])]
    texts = [student_text(p, L, i) for _, p, L, i in jobs]
    which = np.array([j[0] for j in jobs])
    known = np.array([bool(PREFIXES.search(L[i])) for _, _, L, i in jobs])
    q = Quick(OUT, 0.0)
    qs = q.score(texts)
    ref = qs[which == 0]  # keep shares are measured on the first set (source code)
    keeps = [float(x) for x in P.get("keeps", [0.1, 0.05, 0.03, 0.02])]
    top = (qs >= np.quantile(ref, 1 - max(keeps))) | known
    sc = Scanner(OUT)
    ms = np.zeros(len(texts)); idx = np.flatnonzero(top)
    t = time.time(); ms[idx] = sc.score([texts[k] for k in idx])
    log(f"{len(jobs):,} candidate lines; model scored {len(idx):,} in {time.time() - t:.0f}s")

    def flagged(mask, k):
        out = set()
        for j in np.flatnonzero(mask & (which == k)):
            _, p, L, i = jobs[j]
            out.update((p, ln + 1) for ln in range(i, block_end(L, i) + 1))
        return out

    best, grid, slack = None, [], float(P.get("f1_slack", 0.0))
    fpw = {short(k) if "@" in k else k: float(v) for k, v in (P.get("fp_weight") or {}).items()}
    sm = int(P.get("smooth", 2))  # thresholds are judged by the mean F1 of their neighbours too: a stable choice, not a lucky spike

    def smooth(v):
        v = np.asarray(v, dtype=float)
        return np.array([v[max(0, i - sm):i + sm + 1].mean() for i in range(len(v))])
    mts = np.arange(0.05, 0.996, 0.025)
    for keep in keeps:
        qt = float(np.quantile(ref, 1 - keep)); sent = (qs >= qt) | known
        rows_ = []
        for mt in mts:
            f = [s.score(flagged(sent & (ms >= mt), k), boot=0, fp_weight=fpw.get(s.name, 1.0))["f1"] for k, s in enumerate(sets)]
            rows_.append({"keep": keep, "quick_threshold": round(qt, 6), "threshold": round(float(mt), 3), "mean_f1": float(np.mean(f)),
                          **{s.name: v for s, v in zip(sets, f)}})
        for r, v in zip(rows_, smooth([r["mean_f1"] for r in rows_])):
            r["stable_f1"] = float(v)
        grid += rows_
        say(progress=0.1 + 0.8 * (keeps.index(keep) + 1) / len(keeps))
    top = max(r["stable_f1"] for r in grid)  # the cheapest setting whose stable F1 is within the slack of the best
    best = max((r for r in grid if r["stable_f1"] >= top - slack), key=lambda r: (-r["keep"], r["stable_f1"]))
    sent = (qs >= best["quick_threshold"]) | known
    isp = np.array([is_prose(p) for _, p, _, _ in jobs])

    def at(tc, tp):
        m = sent & np.where(isp, ms >= tp, ms >= tc)
        f = [s.score(flagged(m, k), boot=0, fp_weight=fpw.get(s.name, 1.0))["f1"] for k, s in enumerate(sets)]
        return float(np.mean(f)), f
    tc = tp = best["threshold"]
    if P.get("prose_threshold", True):  # coordinate search: prose files get their own threshold (stable choice too)
        for _ in range(2):
            for side in ("prose", "code"):
                vals = smooth([at(tc, t)[0] if side == "prose" else at(t, tp)[0] for t in mts])
                t = round(float(mts[int(np.argmax(vals))]), 3)
                if side == "prose":
                    tp = t
                else:
                    tc = t
        mean, f = at(tc, tp)
        log(f"prose threshold: code {tc}, prose {tp}: mean_f1 {best['mean_f1']:.3f} -> {mean:.3f} "
            + ", ".join(f"{s.name} {v:.3f}" for s, v in zip(sets, f)))
        best = {**best, "threshold": tc, "threshold_prose": tp, "mean_f1": mean, **{s.name: v for s, v in zip(sets, f)}}
    final = sent & np.where(isp, ms >= tp, ms >= tc)
    import re
    classes = [("placeholder", re.compile(r"(?i)x{4,}|\*{3,}|<[a-z_ -]+>|\$\{|your[_-]?(api|key|token|secret|pass)|changeme|example|dummy|redacted")),
               ("url", re.compile(r"https?://")), ("uuid", re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")),
               ("hex-hash", re.compile(r"(?i)\b[0-9a-f]{32,}\b")), ("base64-blob", re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")),
               ("path", re.compile(r"(/[\w.-]+){3,}")), ("assignment", re.compile(r"[=:]"))]

    def cls(line):
        return next((n for n, rx in classes if rx.search(line)), "other")
    mask = re.compile(r"[A-Za-z0-9+/=_.~-]{8,}")

    def masked(line):  # values hidden: every run of 8+ key-like characters becomes <length>
        return mask.sub(lambda m: f"<{len(m.group())}>", line.strip())[:160]
    alarms, examples = {}, {}
    for k, s_ in enumerate(sets):  # false alarms at the chosen setting, by line shape and file type (counts only)
        truth = {(r["path"], l) for r in s_.rows for a, b, g in r.get("spans", []) if g == "T" for l in range(a, b + 1)} | \
                {(r["path"], l) for r in s_.rows for at, g in r.get("cands", []) if g == "T" for l in at}
        neg = {(r["path"], l) for r in s_.rows for a, b, g in r.get("spans", []) if g == "F" for l in range(a, b + 1)} | \
              {(r["path"], l) for r in s_.rows for at, g in r.get("cands", []) if g == "F" for l in at}
        c = {}
        for j in np.flatnonzero(final & (which == k)):
            _, p, L, i = jobs[j]
            if not any((p, ln + 1) in truth for ln in range(i, block_end(L, i) + 1)):
                lab = "decoy" if any((p, ln + 1) in neg for ln in range(i, block_end(L, i) + 1)) else "unlabelled"
                key = f"{lab} {cls(L[i])} {os.path.splitext(p)[1].lower() or '(none)'}"
                c[key] = c.get(key, 0) + 1
                ex = examples.setdefault(s_.name, {}).setdefault(key, [])
                if len(ex) < 12:
                    ex.append(masked(L[i]))
        alarms[s_.name] = dict(sorted(c.items(), key=lambda x: -x[1])[:25])
        log(f"{s_.name} false-alarm lines by shape and file type: " + ", ".join(f"{a} {n}" for a, n in list(alarms[s_.name].items())[:10]))
    misses, miss_ex = miss_report(sets, jobs, which, sent, final, flagged, masked)
    log(f"chosen within F1 slack {slack}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in best.items()))
    if "threshold_prose" in best:
        cfg["threshold_prose"] = best["threshold_prose"]
    cfg.update(threshold=best["threshold"], quick_threshold=best["quick_threshold"],
               tuned_on=", ".join(s.name for s in sets) + ": mean F1")
    json.dump(cfg, open(os.path.join(OUT, "leakwise.json"), "w"), indent=1)
    evals = {f"bench.{s.name}.f1": best[s.name] for s in sets}
    evals.update({"bench.tune.mean_f1": best["mean_f1"], "bench.tune.keep": best["keep"], "threshold": best["threshold"]})
    evals["bench.tune.sent_share"] = float(sent[which == 0].mean())
    examples = {n: {k: v for k, v in e.items() if k in alarms[n]} for n, e in examples.items()}
    evals.update({f"bench.tune.missed.{n}.{st}": v for n, c in misses.items() for st, v in c.items()})
    return evals, {"best": best, "grid": grid, "false_alarms": alarms, "examples": examples, "missed": misses, "missed_examples": miss_ex}


def miss_report(sets, jobs, which, sent, final, flagged, masked):
    """Where each missed real secret was lost: unscannable file, ignore marker, noise filter, candidate filter,
    quick stage, or model threshold. Counts per set, plus a few masked example lines per stage."""
    from leakwise.candidates import candidate_lines, noise
    from leakwise.scan import ignored
    pos = {(which[j], jobs[j][1], jobs[j][3]): j for j in range(len(jobs))}
    out, ex = {}, {}
    for k, s_ in enumerate(sets):
        hit = flagged(final, k)
        c = {}
        for r in s_.rows:
            units = [(a, b) for a, b, g in r.get("spans", []) if g == "T"] + [(min(at), max(at)) for at, g in r.get("cands", []) if g == "T"]
            if not units:
                continue
            L = r["text"].split("\n")
            loose = None
            for a, b in units:
                lines = range(a - 1, min(b, len(L)))
                if any((r["path"], ln + 1) in hit for ln in lines):
                    st = "found"
                elif not scannable(r["path"], r["text"]):
                    st = "unscannable"
                else:
                    js = [pos[(k, r["path"], i)] for i in lines if (k, r["path"], i) in pos]
                    if any(sent[j] for j in js):
                        st = "model"
                    elif js:
                        st = "quick"
                    else:
                        loose = set(candidate_lines(L)) if loose is None else loose
                        if any(ignored(L[i]) for i in lines):
                            st = "ignore-marker"
                        elif any(i in loose and noise(L[i]) for i in lines):
                            st = "noise-filter"
                        elif any(i in loose for i in lines):
                            st = "strict-filter"
                        else:
                            st = "no-candidate"
                c[st] = c.get(st, 0) + 1
                if st != "found":
                    e = ex.setdefault(s_.name, {}).setdefault(st, [])
                    if len(e) < 10 and 0 <= a - 1 < len(L):
                        e.append(os.path.splitext(r["path"])[1] + " " + masked(L[a - 1]))
        out[s_.name] = dict(sorted(c.items(), key=lambda x: -x[1]))
        log(f"{s_.name} real secrets by outcome: " + ", ".join(f"{a} {n}" for a, n in out[s_.name].items()))
    return out, ex


def test():
    import scanners
    from leakwise.scan import Scanner
    sets = {short(B["dataset_id"]): B["train_dataset"], **{short(i): p for i, p in B["datasets"].items()}}
    tools = P.get("tools", [])
    unknown = [t for t in tools if t not in scanners.ALL]
    if unknown:
        raise SystemExit(f"unknown tools {unknown}; known: {', '.join(scanners.ALL)}")
    sc = Scanner(MODEL)
    evals, report, steps, n = {}, {}, len(sets) * (1 + len(tools)), 0
    for name, path in sets.items():
        s = ScanSet.load(name, path)
        work = tempfile.mkdtemp(prefix="lwbench-")
        s.write(work)
        rel = lambda p: os.path.relpath(os.path.abspath(p), work)
        report[name] = {}
        t = time.time()
        sc.timing = {}
        found = {(rel(f["path"]), ln) for f in sc.scan_path(work) for ln in range(f["line"], f.get("end_line", f["line"]) + 1)}
        res = s.score(found) | {"seconds": time.time() - t, "prep_seconds": sc.timing.get("prep", 0),
                                "model_seconds": sc.timing.get("model", 0), "lines_scored": sc.timing.get("lines_scored", 0)}
        report[name]["leakwise"] = res
        evals.update({f"bench.{name}.{k}": v for k, v in res.items() if k in ("f1", "f1_lo", "f1_hi", "precision", "recall", "seconds",
                                                                         "prep_seconds", "model_seconds", "lines_scored")})
        n += 1; say(progress=0.95 * n / steps)
        log(f"{name}: leakwise F1 {res['f1']:.3f} [{res['f1_lo']:.3f}-{res['f1_hi']:.3f}] in {res['seconds']:.0f}s "
            f"(prep {res['prep_seconds']:.0f}s, model {res['model_seconds']:.0f}s for {res['lines_scored']:,} lines; "
            f"precision {res['precision']:.3f}, recall {res['recall']:.3f})")
        for tool in tools:
            t = time.time()
            try:
                label, flags = scanners.ALL[tool](work, B["tools_dir"])
            except Exception as e:  # one broken or hung tool must not stop the others
                report[name][tool] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                log(f"{name}: {tool} failed: {type(e).__name__}"); n += 1
                continue
            res = s.score(flags) | {"seconds": time.time() - t, "version": label}
            report[name][tool] = res
            evals.update({f"tools.{name}.{tool}.{k}": v for k, v in res.items() if k in ("f1", "f1_lo", "f1_hi", "seconds")})
            n += 1; say(progress=0.95 * n / steps)
            log(f"{name}: {label} F1 {res['f1']:.3f} [{res['f1_lo']:.3f}-{res['f1_hi']:.3f}] in {res['seconds']:.0f}s")
        shutil.rmtree(work, ignore_errors=True)
        for f in os.listdir(os.path.dirname(work)):  # tool reports next to the work folder (they hold findings)
            if f.startswith(os.path.basename(work)):
                os.remove(os.path.join(os.path.dirname(work), f))
    if P.get("profile"):
        evals.update(profile(sets))
    return evals, report


def profile(sets):
    """Model-stage throughput by sessions x threads x batch, on the unique lines the model sees in a real scan of the
    first set (after the filter and quick stage; no labels used)."""
    from leakwise.quick import Quick
    from leakwise.scan import _prep
    cfg = json.load(open(os.path.join(MODEL, "leakwise.json")))
    s = ScanSet.load("p", next(iter(sets.values())))
    items = [(r["path"], r["text"].split("\n"), None) for r in s.rows if scannable(r["path"], r["text"])]
    texts = list(dict.fromkeys(k[2] for k in _prep(items, True, "student", Quick(MODEL, cfg["quick_threshold"]))))[:8000]
    log(f"profile: {len(texts):,} unique model lines")
    from leakwise.scan import Scanner
    out, cores = {}, os.cpu_count() or 4
    for tp in ("true", "false"):
        for n, th, bs in ((1, cores, 32), (1, cores, 128), (2, cores // 2, 32), (cores, 1, 32)):
            os.environ.update(LEAKWISE_SESSIONS=str(n), LEAKWISE_THREADS=str(max(1, th)), LEAKWISE_BATCH=str(bs), TOKENIZERS_PARALLELISM=tp)
            sc = Scanner(MODEL)
            sc.score(texts[:300])  # warm-up
            t = time.time(); sc.score(texts); rate = len(texts) / (time.time() - t)
            out[f"speed.s{n}_t{max(1, th)}_b{bs}_tok{tp[0]}"] = rate
            log(f"profile: {n} sessions x {max(1, th)} threads, batch {bs}, tokenizer pool {tp}: {rate:.0f} lines/s")
    return out


evals, report = tune() if B["mode"] == "tune" else test()
with open(os.path.join(OUT, "result.json"), "w") as f:
    json.dump({"evals": evals, "report": report}, f, indent=1)
