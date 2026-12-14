"""Stage 1.5: linear model on character n-grams of the judged line. Cheap; removes obvious non-secrets."""
import os

import numpy as np


def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2 ** 20, alternate_sign=False, norm="l2")


def words():
    """Hashed words and word pairs of the line, identifiers split at case changes (format 2 of quick.npz)."""
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="word", token_pattern=r"[A-Z]?[a-z]+|[A-Z]{2,}(?![a-z])|\d+", lowercase=True,
                             ngram_range=(1, 2), n_features=2 ** 18, alternate_sign=False, norm="l2")


def features(texts: list[str], fmt: int = 1):
    """Feature matrix of focus() strings: character n-grams, plus words for format 2."""
    x = vectorizer().transform(texts)
    if fmt >= 2:
        from scipy.sparse import hstack
        x = hstack([x, words().transform(texts)]).tocsr()
    return x


def focus(text: str) -> str:
    """File hint plus the judged line, from a make_text() or student_text() string."""
    if not text.startswith("file: "):  # student_text: judged line, then file hint
        parts = text.split("\n")
        return "file: " + (parts[1] if len(parts) > 1 else "") + " " + parts[0]
    head, _, rest = text.partition("\n")
    line = rest.split("\n>> ", 1)[1].split("\n")[0] if "\n>> " in rest else rest
    return head + " " + line


class Quick:
    def __init__(self, model_dir: str, threshold: float):
        d = np.load(os.path.join(model_dir, "quick.npz"))
        self.coef, self.b, self.threshold = d["coef"], float(d["intercept"]), threshold
        self.fmt = int(d["format"]) if "format" in d else 1

    def score(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        z = features([focus(t) for t in texts], self.fmt) @ self.coef + self.b
        return 1 / (1 + np.exp(-z))

    def keep(self, texts: list[str]) -> list[bool]:
        return list(self.score(texts) >= self.threshold)
