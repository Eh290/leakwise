"""Fast checks that need no model: the candidate filter and multi-line key blocks."""
from leakwise.candidates import is_candidate
from leakwise.features import file_hint, make_text
from leakwise.scan import block_end


def test_candidates_catch_common_shapes():
    for line in ['password = "hunter2xyz"', "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
                 'url = "postgres://app:s3cr3tpass@db.internal:5432/app"', "-----BEGIN RSA PRIVATE KEY-----",
                 "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc"]:
        assert is_candidate(line), line


def test_candidates_skip_plain_code():
    for line in ["x = compute(a, b)", "# This is a readme line", "", "for i in range(10):"]:
        assert not is_candidate(line), line


def test_pem_block():
    lines = ["x", "-----BEGIN RSA PRIVATE KEY-----", "MIIEow", "abcd", "-----END RSA PRIVATE KEY-----", "y"]
    assert block_end(lines, 1) == 4


def test_single_line_is_its_own_block():
    assert block_end(['token = "abc"'], 0) == 0


def test_features():
    assert file_hint("src/tests/test_auth.py") == ".py test"
    assert file_hint("docs/setup.md") == ".md doc"
    text = make_text("app/config.py", ["a = 1", 'key = "x"', "b = 2"], 1)
    assert ">> key" in text and "a = 1" in text and "b = 2" in text


def test_strict_filter_keeps_known_formats_and_assignments():
    from leakwise.candidates import candidate_lines
    lines = ["x = 1", 'password = "hunter2abc"', "the password field", "AKIAQ3EGTRP7VWN5HZLM", "-----BEGIN RSA PRIVATE KEY-----"]
    assert candidate_lines(lines, strict=True) == [1, 3, 4]


def test_resolve_model_prefers_fast_folder(tmp_path):
    from leakwise.__main__ import resolve_model
    (tmp_path / "fast").mkdir(); (tmp_path / "fast" / "leakwise.json").write_text("{}")
    assert resolve_model(str(tmp_path), False) == str(tmp_path / "fast")
    assert resolve_model(str(tmp_path), True) == str(tmp_path)


def test_ignore_markers():
    from leakwise.scan import ignored
    assert ignored('key = "abc"  # leakwise:ignore') and ignored("x = 1 // gitleaks:allow")
    assert not ignored('key = "abc"')


def test_redact_hides_values_and_keeps_names():
    from leakwise.__main__ import redact
    out = redact('DB_PASSWORD = "Xk9#mQ2vLp8!rT4wZs"; token=ghp_R8xKq2LmZ7vNw3PtY6sJb9DfHc4Ga1Ue5WoQ')
    assert "Xk9#mQ2v" not in out and "R8xKq2Lm" not in out and "DB_PASSWORD" in out


def test_fingerprint_is_stable_and_secret_free():
    from leakwise.__main__ import fingerprint
    a = fingerprint({"path": "a.py", "text": ' pw = "s3cretvalue" '})
    assert a == fingerprint({"path": "a.py", "text": 'pw = "s3cretvalue"'}) and "s3cret" not in a


def test_rules_name_known_formats():
    from leakwise.rules import Rules
    r = Rules()
    assert r.find("x.py", ['t = "ghp_R8xKq2LmZ7vNw3PtY6sJb9DfHc4Ga1Ue5WoQ"']).get(0) == "github-pat"
    assert r.find("x.py", ["x = compute(a, b)"]) == {}


def test_strict_filter_catches_comparisons_and_prefixed_names():
    from leakwise.candidates import candidate_lines
    lines = ['assert cfg["password"] == "phdown"', "PGPASSWORD: 'oofejmyn'", "the password field", "monkey = 5"]
    assert candidate_lines(lines, strict=True) == [0, 1]


def test_excludes():
    from leakwise.__main__ import excluded
    assert excluded("./vendor/lib.py", ["vendor/"]) and excluded("a/b/test.min.js", ["*.min.js"])
    assert not excluded("src/app.py", ["vendor/"])
