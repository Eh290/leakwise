"""Scan benchmark sets: load, write to disk for scanners, score flagged lines with bootstrap intervals.

A set is JSONL, one row per file: {"repo", "path", "text", "scoring", "spans": [[first, last, "T"|"F"|"X"], ...]}
(scoring "runs") or "cands": [[[line, ...], "T"|"F"], ...] (scoring "candidates").
Lines are 1-based. scoring "runs" (source repositories, CredData): each T span is one secret, found when any of its
lines is flagged; flagged lines (minus X lines) group into runs of consecutive lines per file, and a run with no T
line is one false alarm. Per-line counts follow CredData's rule. scoring "candidates" (issue reports): each labelled
candidate counts once; a T candidate is found when one of its lines is flagged, an F candidate that is flagged is a
false alarm, unlabelled lines do not count. 95% intervals: 2,000 bootstrap resamples of repositories."""
import json, os, random

import numpy as np


class ScanSet:
    def __init__(self, name: str, rows: list[dict]):
        self.name, self.rows = name, rows
        self.scoring = rows[0]["scoring"] if rows else "runs"
        self.repos = sorted({r["repo"] for r in rows})

    @classmethod
    def load(cls, name: str, path: str) -> "ScanSet":
        return cls(name, [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()])

    def lines(self):
        """(path, lines) for every file, in memory."""
        return [(r["path"], r["text"].split("\n")) for r in self.rows]

    def write(self, root: str) -> list[str]:
        """Write every file under root (same relative paths); returns the absolute paths."""
        out = []
        for r in self.rows:
            dst = os.path.join(root, r["path"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w", encoding="utf-8", newline="") as f:
                f.write(r["text"])
            out.append(dst)
        return out

    def _counts(self, flagged: set) -> np.ndarray:
        """Per repository: runs -> [secret tp, fn, fp, line tp, fp, fn]; candidates -> [tp, fn, fp, 0, 0, 0]."""
        idx = {rp: k for k, rp in enumerate(self.repos)}
        by_path = {}
        for q, l in flagged:
            by_path.setdefault(q, set()).add(l)
        c = np.zeros((len(self.repos), 6))
        for r in self.rows:
            k, mine = idx[r["repo"]], by_path.get(r["path"], set())
            if self.scoring == "candidates":
                for at, g in r["cands"]:
                    hit = any(l in mine for l in at)
                    if g == "T":
                        c[k, 0 if hit else 1] += 1
                    elif g == "F" and hit:
                        c[k, 2] += 1
                continue
            spans = r["spans"]
            truth = {l for a, b, g in spans if g == "T" for l in range(a, b + 1)}
            mine = mine - ({l for a, b, g in spans if g == "X" for l in range(a, b + 1)} - truth)
            for a, b in dict.fromkeys((a, b) for a, b, g in spans if g == "T"):
                c[k, 0 if any(l in mine for l in range(a, b + 1)) else 1] += 1
            c[k, 3] += len(truth & mine); c[k, 4] += len(mine - truth); c[k, 5] += len(truth - mine)
            run = []
            for l in sorted(mine) + [None]:  # runs of consecutive flagged lines; a run without a secret is a false alarm
                if l is not None and run and l == run[-1] + 1:
                    run.append(l); continue
                if run and not any(x in truth for x in run):
                    c[k, 2] += 1
                run = [l]
        return c

    def score(self, flagged: set, boot: int = 2000, fp_weight: float = 1.0) -> dict:
        """flagged = {(relative path, 1-based line)}. F1, precision, recall, 95% interval of F1.
        fp_weight > 1 counts each false alarm that many times: scores as if real secrets were rarer (for tuning)."""
        c = self._counts(set(flagged))
        c[:, 2] *= fp_weight

        def f1(t):
            return 2 * t[0] / max(1, 2 * t[0] + t[1] + t[2])
        t = c.sum(0)
        res = {"f1": f1(t), "precision": t[0] / max(1, t[0] + t[2]), "recall": t[0] / max(1, t[0] + t[1]),
               "repos": len(self.repos), "positives": int(t[0] + t[1]),
               "found": int(t[0]), "missed": int(t[1]), "false_alarms": int(t[2])}
        if self.scoring == "runs":
            res["line_f1"] = 2 * t[3] / max(1, 2 * t[3] + t[4] + t[5])
        if boot:
            rng = random.Random(7)
            n = len(self.repos)
            vals = sorted(f1(c[[rng.randrange(n) for _ in range(n)]].sum(0)) for _ in range(boot))
            res["f1_lo"], res["f1_hi"] = vals[int(0.025 * boot)], vals[int(0.975 * boot) - 1]
        return {k: float(v) for k, v in res.items()}
