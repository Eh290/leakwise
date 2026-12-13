"""Convert gitleaks' rule catalog (MIT, https://github.com/gitleaks/gitleaks/blob/master/config/gitleaks.toml)
into leakwise/data/rules.json with Python-compatible regexes. The generic rule is left out (the model covers
generic secrets). usage: import_gitleaks_rules.py gitleaks.toml leakwise/data/rules.json"""
import json, re, sys, tomllib


def scope_inline_flags(rx: str, top: bool = True) -> str:
    """Go applies a mid-pattern (?i) to the rest of the enclosing group; Python only allows it at the start.
    Rewrite each later (?i) as a scoped (?i:...) group running to the end of the enclosing group."""
    out, i = [], 0
    while True:
        k = rx.find("(?i)", i)
        if k < 0 or (k == 0 and top):
            out.append(rx[i:]); break
        depth, j, cls = 0, k + 4, False
        while j < len(rx):
            c = rx[j]
            if c == "\\":
                j += 2; continue
            if cls:
                cls = c != "]"
            elif c == "[":
                cls = True
                if rx[j + 1:j + 2] == "]":
                    j += 1
            elif c == "(":
                depth += 1
            elif c == ")":
                if depth == 0:
                    break
                depth -= 1
            elif c == "|" and depth == 0:
                break
            j += 1
        out.append(rx[i:k] + "(?i:" + scope_inline_flags(rx[k + 4:j], False) + ")"); i = j
    return "".join(out)


def py(rx: str) -> str:
    rx = rx.replace(r"\z", r"\Z")
    if rx.startswith("(?i)"):  # already case-insensitive throughout: later (?i) are redundant
        return "(?i)" + rx[4:].replace("(?i)", "")
    return scope_inline_flags(rx)


def conv_allow(a: dict) -> dict:
    return {"target": a.get("regexTarget", "secret"), "regexes": [py(r) for r in a.get("regexes", [])],
            "stopwords": [s.lower() for s in a.get("stopwords", [])], "paths": [py(p) for p in a.get("paths", [])],
            "condition": a.get("condition", "OR")}


def main(src, dst):
    cfg = tomllib.load(open(src, "rb"))
    rules, skipped = [], []
    for r in cfg["rules"]:
        if "regex" not in r or r["id"] == "generic-api-key":
            skipped.append(r["id"]); continue
        rx = py(r["regex"])
        try:
            re.compile(rx)
            allows = [conv_allow(a) for a in r.get("allowlists", [])]
            for a in allows:
                for x in a["regexes"] + a["paths"]:
                    re.compile(x)
        except re.error as e:
            skipped.append(f"{r['id']} ({e})"); continue
        rules.append({"id": r["id"], "regex": rx, "group": r.get("secretGroup", 0), "entropy": r.get("entropy", 0),
                      "keywords": [k.lower() for k in r.get("keywords", [])], "allow": allows})
    g = cfg.get("allowlist", {})
    out = {"source": "gitleaks config/gitleaks.toml (MIT, Copyright (c) 2019 Zachary Rice)", "rules": rules,
           "global_allow": conv_allow({"regexes": g.get("regexes", []), "stopwords": g.get("stopwords", []),
                                       "paths": g.get("paths", [])})}
    json.dump(out, open(dst, "w"), indent=0)
    print(f"{len(rules)} rules written, skipped: {skipped}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
