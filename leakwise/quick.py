"""Stage 1.5: linear model on character n-grams of the judged line. Cheap; removes obvious non-secrets."""
import os

import numpy as np


def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2 ** 20, alternate_sign=False, norm="l2")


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
        self.vec = vectorizer()

    def keep(self, texts: list[str]) -> list[bool]:
        if not texts:
            return []
        z = self.vec.transform([focus(t) for t in texts]) @ self.coef + self.b
        return list(1 / (1 + np.exp(-z)) >= self.threshold)
