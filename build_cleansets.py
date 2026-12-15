"""Remove everything seen in training or validation from the test sets. Prints counts only, never values.
usage: build_cleansets.py HUBSETS_DIR CREDDATA_DIR ISSUES_DATA_DIR OUT_DIR

The same rules apply to secrets and non-secrets:
- CredData: a labelled value that occurs in a training or validation row, and a line identical to one the model was
  trained or validated on, is set to X (ignored by benchkit: neither a find, a miss nor a false alarm).
- Issue reports: an issue with the same text as a training or validation issue, or sharing 80% of its lines with one,
  is dropped; a candidate string that occurs in a training or validation row or issue is dropped."""
import csv, glob, json, os, re, sys
from multiprocessing import get_context
from collections import Counter, defaultdict

HUB, SRC, ISS, OUT = sys.argv[1:5]
os.makedirs(OUT, mode=0o700, exist_ok=True)
csv.field_size_limit(10 ** 9)
WORD = re.compile(r"[A-Za-z0-9_]+")
MIN = 6  # shorter values match by chance


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def issues_csv(name):
    return list(csv.DictReader(open(os.path.join(ISS, name + ".csv"), encoding="utf-8")))


class Seen:
    """Is a string in the seen text, on word boundaries? Rows are looked up by their rarest word."""
    def __init__(self, texts):
        self.texts = list(dict.fromkeys(texts))
        self.index = defaultdict(list)
        for i, t in enumerate(self.texts):
            for w in set(WORD.findall(t)):
                self.index[w].append(i)
        self.cache = {}

    def has(self, s):
        s = s.strip()
        if len(s) < MIN:
            return False
        if s not in self.cache:
            words = WORD.findall(s)
            self.cache[s] = False
            if words:
                rows = min((self.index.get(w, []) for w in words), key=len)
                rx = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])")
                self.cache[s] = any(rx.search(self.texts[i]) for i in rows)
        return self.cache[s]


def write(name, rows):
    path = os.path.join(OUT, name + ".jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)


row_texts = [r["text"] for n in ("train", "val") for r in jsonl(os.path.join(HUB, n + ".jsonl"))]
seen_lines = {l.strip() for t in row_texts for l in t.split("\n")[:1] if len(l.strip()) >= MIN}
seen = Seen(row_texts)
print(f"seen rows: {len(row_texts):,}, distinct judged lines: {len(seen_lines):,}", flush=True)

# CredData
meta = defaultdict(list)
for f in glob.glob(os.path.join(SRC, "meta", "*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        meta[r["FilePath"], int(r["LineStart"]), int(r["LineEnd"])].append(r)
num = lambda v: int(float(v)) if v not in ("", None) else -1
n, out = Counter(), []
for r in jsonl(os.path.join(HUB, "creddata-test.jsonl")):
    lines, spans, kept = r["text"].split("\n"), [], set()
    for a, b, g in r["spans"]:
        body = lines[a - 1:b]
        if a == b:
            vals = []
            for m in meta[r["path"], a, b]:
                s, e = num(m["ValueStart"]), num(m["ValueEnd"])
                if s >= 0 and body:
                    vals.append(body[0][s:e] if e > s else body[0][s:])
            hit = any(seen.has(v) for v in vals) or (bool(body) and body[0].strip() in seen_lines)
        else:  # multi-line: any long line of the body, headers aside
            hit = any(seen.has(l) for l in body if len(l.strip()) >= 32 and "-----" not in l)
        n[g, "spans"] += 1
        n[g, "removed"] += hit
        spans.append([a, b, "X" if hit else g])
        if g == "T" and not hit:
            kept |= set(range(a, b + 1))
    covered = {l for a, b, g in spans if g == "X" for l in range(a, b + 1)}
    extra = [i for i, l in enumerate(lines, 1) if l.strip() in seen_lines and i not in kept and i not in covered]
    n["seen unlabelled lines"] += len(extra)
    spans = [s for s in spans if not (s[2] != "X" and s[0] == s[1] and s[0] in covered and s[0] not in kept)]
    out.append(r | {"spans": spans + [[i, i, "X"] for i in extra]})
write("creddata-test", out)
print("creddata-test:", {str(k): v for k, v in n.items()}, flush=True)

# Issue reports
norm = lambda t: "\n".join(x for x in (l.strip() for l in t.replace("\r", "\n").split("\n")) if x)
old = list(dict.fromkeys(norm(r["text"]) for s in ("train", "val") for r in issues_csv(s)))
whole, by_line = set(old), defaultdict(set)
for i, t in enumerate(old):
    for l in set(t.split("\n")):
        if len(l) >= 12:
            by_line[l].add(i)
blob = "\n".join(row_texts + [r["text"].replace("\r\n", "\n") for s in ("train", "val") for r in issues_csv(s)])


def in_blob(c):
    return c in blob


for name, part in (("issues-test", "test"), ("issues-wild", "test_wild")):
    raw = defaultdict(set)  # issue text -> its candidate strings
    for r in issues_csv(part):
        raw[r["text"].replace("\r\n", "\n").replace("\r", "\n")].add(r["candidate_string"].strip())
    strings = sorted({c for v in raw.values() for c in v if len(c) >= MIN})
    with get_context("fork").Pool(8) as pool:  # forked: shares blob
        known = {c for c, hit in zip(strings, pool.map(in_blob, strings, chunksize=20)) if hit}
    n, out = Counter(), []
    for r in jsonl(os.path.join(HUB, name + ".jsonl")):
        t, lines = norm(r["text"]), r["text"].split("\n")
        n["issues"] += 1
        n["secrets"] += sum(g == "T" for _, g in r["cands"])
        n["non-secrets"] += sum(g == "F" for _, g in r["cands"])
        mine = {l for l in t.split("\n") if len(l) >= 12}
        share = Counter(i for l in mine for i in by_line.get(l, ()))
        if t in whole or (mine and share and share.most_common(1)[0][1] >= 0.8 * len(mine)):
            n["issues dropped"] += 1
            continue
        cands, gone = [], set()
        for at, g in r["cands"]:
            here = [c for c in raw[r["text"]] if any(c in lines[l - 1] for l in at)]
            if any(lines[l - 1].strip() in seen_lines for l in at) or any(c in known for c in here):
                gone |= set(at)
            else:
                cands.append([at, g])
        cands = [c for c in cands if not gone.intersection(c[0])]
        if cands:
            out.append(r | {"cands": cands})
            n["issues kept"] += 1
            n["secrets kept"] += sum(g == "T" for _, g in cands)
            n["non-secrets kept"] += sum(g == "F" for _, g in cands)
    write(name, out)
    print(name + ":", dict(n), flush=True)
