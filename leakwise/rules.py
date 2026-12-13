"""Known secret formats (provider keys and tokens), from gitleaks' rule catalog (MIT). A rule hit names the
secret type and always reaches the model; see data/rules.json and tools/import_gitleaks_rules.py."""
import bisect, json, os, re, warnings

from .candidates import entropy

_DEFAULT = os.path.join(os.path.dirname(__file__), "data", "rules.json")


class _Allow:
    def __init__(self, a: dict):
        self.target = a["target"]
        self.regexes = [re.compile(r) for r in a["regexes"]]
        self.stopwords = a["stopwords"]
        self.paths = [re.compile(p) for p in a["paths"]]
        self.all = a.get("condition") == "AND"

    def allows(self, path: str, secret: str, match: str, line: str) -> bool:
        target = {"secret": secret, "match": match, "line": line}.get(self.target, secret)
        checks = []
        if self.regexes:
            checks.append(any(r.search(target) for r in self.regexes))
        if self.stopwords:
            low = secret.lower()
            checks.append(any(w in low for w in self.stopwords))
        if self.paths:
            checks.append(any(p.search(path) for p in self.paths))
        if not checks:
            return False
        return all(checks) if self.all else any(checks)


class Rules:
    def __init__(self, path: str = _DEFAULT):
        d = json.load(open(path))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.rules = [(r["id"], re.compile(r["regex"]), r["group"], r["entropy"], r["keywords"],
                           [_Allow(a) for a in r["allow"]]) for r in d["rules"]]
            self.glob = _Allow(d["global_allow"])

    def find(self, path: str, lines: list[str]) -> dict[int, str]:
        """0-based line index -> rule id of the first known-format secret on that line."""
        text = "\n".join(lines)
        low = text.lower()
        starts, hits = None, {}
        for rid, rx, group, min_ent, keywords, allows in self.rules:
            if keywords and not any(k in low for k in keywords):
                continue
            for m in rx.finditer(text):
                secret = m.group(group) if group else next((g for g in m.groups() if g), m.group(0))
                if not secret or (min_ent and entropy(secret) < min_ent):
                    continue
                if starts is None:
                    starts = [0]
                    for L in lines[:-1]:
                        starts.append(starts[-1] + len(L) + 1)
                i = bisect.bisect_right(starts, m.start(m.lastindex or 0) if m.lastindex else m.start()) - 1
                line = lines[i]
                if self.glob.allows(path, secret, m.group(0), line) or any(a.allows(path, secret, m.group(0), line) for a in allows):
                    continue
                hits.setdefault(i, rid)
        return hits
