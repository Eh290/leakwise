"""Stage 1: cheap, high-recall filter that picks lines worth showing to the model.

A line is a candidate when it has a credential-like keyword next to a value, a known key prefix or header,
or a long high-entropy token. Recall matters more than precision here: the model removes the false alarms.
"""
import math
import re

KEYWORDS = re.compile(
    r"(pass(word|wd|phrase)?|pwd|secret|token|api[_.-]?key|apikey|access[_.-]?key|auth|credential|cred|private[_.-]?key|"
    r"client[_.-]?id|client[_.-]?secret|bearer|basic|session|cookie|salt|nonce|signature|sig|key|jwt|otp|seed|pin|"
    r"login|user(name)?|conn(ection)?[_.-]?str(ing)?|dsn|webhook)", re.I)
ASSIGN = re.compile(r"[:=]|=>|->|\(\s*['\"]|\bas\b|<value>|:\s*['\"]", re.I)
PREFIXES = re.compile(
    r"(AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{12,}|gh[pousr]_[0-9A-Za-z]{20,}|github_pat_|glpat-|xox[abposr]-|sk_(live|test)_|"
    r"rk_(live|test)_|pk_(live|test)_|AIza[0-9A-Za-z_-]{20,}|ya29\.|eyJ[0-9A-Za-z_-]{8,}\.|-----BEGIN|PRIVATE KEY|"
    r"SG\.[0-9A-Za-z_-]{16,}|sq0(atp|csp)-|shpat_|npm_[0-9A-Za-z]{20,}|dop_v1_|hf_[0-9A-Za-z]{20,}|"
    r"[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@|Authorization|Bearer\s|Basic\s[0-9A-Za-z+/=]{8,}", re.I)
TOKEN = re.compile(r"[0-9A-Za-z+/=_\-.~]{16,}")


def entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in (s.count(ch) for ch in set(s)))


def high_entropy_token(line: str) -> bool:
    for t in TOKEN.findall(line):
        if len(t) >= 20 and entropy(t) >= 3.5 and not t.isalpha():
            return True
    return False


def is_candidate(line: str) -> bool:
    if len(line) > 4000 or not line.strip():
        return False
    if PREFIXES.search(line):
        return True
    if KEYWORDS.search(line) and (ASSIGN.search(line) or high_entropy_token(line)):
        return True
    return high_entropy_token(line)



# Fast whole-file versions. Text is lowercased once, so these case-sensitive lowercase patterns match exactly what
# the re.I patterns above match (ASCII). Every alternative starts with a literal, which Python's re searches quickly.
TOKEN20 = re.compile(r"[0-9A-Za-z+/=_\-.~]{20,}")
KW_L = re.compile(
    r"pass|pwd|secret|token|api|access|auth|cred|private|client|bearer|basic|session|cookie|salt|nonce|sig|key|jwt|otp|"
    r"seed|pin|login|user|conn|dsn|webhook")
PREFIXES_L = re.compile(
    r"(akia|asia|agpa|aida|aroa)[0-9a-z]{12,}|gh[pousr]_[0-9a-z]{20,}|github_pat_|glpat-|xox[abposr]-|sk_(live|test)_|"
    r"rk_(live|test)_|pk_(live|test)_|aiza[0-9a-z_-]{20,}|ya29\.|eyj[0-9a-z_-]{8,}\.|-----begin|private key|"
    r"sg\.[0-9a-z_-]{16,}|sq0(atp|csp)-|shpat_|npm_[0-9a-z]{20,}|dop_v1_|hf_[0-9a-z]{20,}|"
    r"://[^\s/:@]+:[^\s/@]+@|authorization|bearer\s|basic\s[0-9a-z+/=]{8,}")


KEYVAL = re.compile(
    r"(?i)((pass(word|wd|phrase)?|secret|token)|(?<![a-z])(pwd?|api[_.-]?key|apikey|access[_.-]?key|auth|credential|creds?|"
    r"private[_.-]?key|client[_.-]?(id|secret)|bearer|session|cookie|salt|nonce|signature|key|jwt|otp|seed|pin|login|"
    r"user(name)?|conn(ection)?[_.-]?str(ing)?|dsn|webhook|hash|sig))[a-z0-9_.\-]*[\"'\]]{0,2}\s*"
    r"(:=|=>|->|==|!=|=|:|\(|,|\s(?=[\"']))\s*(@?[\"'][^\"'\n]{3,}|\S{4,})")


# Lines that look like secrets to an entropy check but are not: embedded files, attachment links, placeholders,
# long dumps. Lines with a known key format are never treated as noise.
_DATA_URI = re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]*", re.I)
_ATTACH = re.compile(r"!\[[^\]]*\]\([^)\s]*\)?|https://(private-)?user-images\.githubusercontent\.com/\S*|https://github\.com/user-attachments/\S*"
                     r"|https://[\w.-]*githubusercontent\.com/[\w/.-]+\.(png|jpe?g|gif|svg|mp4)\S*", re.I)
_PLACEHOLDER = re.compile(r"(?i)([:=]\s*[\"']?)(<[a-z0-9_ -]{2,40}>|\$\{[a-z0-9_]+\}|\{\{\s*[\w.]+\s*\}\}|x{6,}|\*{4,}|"
                          r"(your|my)[_-]?(api[_-]?)?(key|token|secret|password|pass)[\w-]*|changeme|replace[_-]?me|placeholder)[\"']?\s*[,;]?\s*$")
_BLOB = re.compile(r"[A-Za-z0-9+/=_-]{300,}")
_KEYNAME = re.compile(r"(?i)secret|passw|token|api[_-]?key|private|auth|credential|ssh-|secure|\bkey\b|cert")


def noise(line: str) -> bool:
    if PREFIXES.search(line):
        return False
    if _PLACEHOLDER.search(line):
        return True
    if _DATA_URI.search(line) or _ATTACH.search(line):  # noise only if nothing secret-like is left without them
        rest = _ATTACH.sub(" ", _DATA_URI.sub(" ", line))
        return not (high_entropy_token(rest) or (KEYWORDS.search(rest) and ASSIGN.search(rest)))
    return bool(_BLOB.search(line)) and not _KEYNAME.search(line)


def candidate_lines(lines: list[str], strict: bool = False) -> list[int]:
    """Indexes of candidate lines: the same lines as is_candidate, much faster on whole files.
    strict=True: a keyword only counts when a value of 4+ characters is assigned to it (about 45% fewer candidates)."""
    import bisect
    text = "\n".join(lines)
    low = text.lower()
    starts, pos = [], 0
    for l in lines:
        starts.append(pos); pos += len(l) + 1

    def idx(off):
        return bisect.bisect_right(starts, off) - 1

    hit = set()
    for m in TOKEN20.finditer(text):
        t = m.group()
        if not t.isalpha() and entropy(t) >= 3.5:
            hit.add(idx(m.start()))
    for m in PREFIXES_L.finditer(low):  # superset (may cross a newline); confirmed per line
        i = idx(m.start())
        if i not in hit and PREFIXES.search(lines[i]):
            hit.add(i)
    kw = {idx(m.start()) for m in KW_L.finditer(low)} - hit  # superset of KEYWORDS lines; confirmed per line
    if strict:
        hit.update(i for i in kw if KEYVAL.search(lines[i]))
    else:
        hit.update(i for i in kw if KEYWORDS.search(lines[i]) and ASSIGN.search(lines[i]))
    return sorted(i for i in hit if len(lines[i]) <= 4000 and lines[i].strip() and not (strict and noise(lines[i])))
