"""Model input for one line: file type hints plus the line and its neighbours, long lines cut around the value."""
import os

DOC_EXT = {".md", ".rst", ".txt", ".adoc", ".html", ".htm"}


def file_hint(path: str) -> str:
    p = path.replace("\\", "/").lower()
    ext = os.path.splitext(p)[1] or "none"
    kind = "test" if ("/test" in p or "test_" in p or "_test" in p or "/spec" in p or "example" in p or "sample" in p) else "src"
    if ext in DOC_EXT:
        kind = "doc"
    return f"{ext} {kind}"


def cut(line: str, n: int, center: int | None = None) -> str:
    line = line.rstrip("\n")
    if len(line) <= n:
        return line
    c = center if center is not None else len(line) // 2
    start = max(0, min(len(line) - n, c - n // 2))
    return line[start:start + n]


def make_text(path: str, lines: list[str], i: int, center: int | None = None) -> str:
    """lines = whole file, i = 0-based index of the line being judged."""
    prev = cut(lines[i - 1], 160) if i > 0 else ""
    nxt = cut(lines[i + 1], 160) if i + 1 < len(lines) else ""
    return f"file: {file_hint(path)}\n{prev}\n>> {cut(lines[i], 360, center)}\n{nxt}"
