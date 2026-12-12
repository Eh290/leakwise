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
