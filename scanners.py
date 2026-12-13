"""Run other secret scanners on a directory and return the (relative path, line) positions they flag.
Live verification is off for every tool: findings are never sent to provider APIs.
TOOLS_DIR holds gitleaks and bench/bin/{detect-secrets,credsweeper,trufflehog,betterleaks,kingfisher}."""
import json, os, subprocess, sys

TIMEOUT = int(os.environ.get("TOOL_TIMEOUT", 1800))  # seconds per tool run; a hung tool fails alone


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, **kw)


def _rel(path, work):
    path = os.path.abspath(path)
    return os.path.relpath(path, work) if path.startswith(work) else path


def _ver(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    return (out.stdout or out.stderr).strip().split("\n")[0].split()[-1]


def gitleaks(work, tools):
    rep = work + "-gitleaks.json"; exe = os.path.join(tools, "gitleaks")
    _run([exe, "dir", work, "--report-format", "json", "--report-path", rep, "--no-banner",
                    "--exit-code", "0", "--max-target-megabytes", "50"])
    return f"gitleaks {_ver([exe, 'version'])}", {(_rel(f["File"], work), ln) for f in json.load(open(rep))
                                                  for ln in range(f["StartLine"], f["EndLine"] + 1)}


def detect_secrets(work, tools):
    # -n / --no-verify: without it detect-secrets sends what it finds to provider APIs (AWS, Slack, Stripe, ...)
    out = _run([os.path.join(tools, "bench", "bin", "detect-secrets"), "scan", "--all-files", "-n", "."], cwd=work).stdout
    return "detect-secrets 1.5.0", {(_rel(os.path.join(work, f), work), h["line_number"])
                                    for f, hs in json.loads(out)["results"].items() for h in hs}


def credsweeper(work, tools):
    # CS_ML_MODEL / CS_ML_CONFIG: a model retrained on the training repositories only (the shipped model saw all of CredData)
    rep = work + "-credsweeper.json"
    extra = ["--ml_model", os.environ["CS_ML_MODEL"], "--ml_config", os.environ["CS_ML_CONFIG"]] if os.environ.get("CS_ML_MODEL") else []
    _run([os.path.join(tools, "bench", "bin", "credsweeper"), "--path", work, "--save-json", rep] + extra)
    flag = {(_rel(l["path"], work), l["line_num"]) for c in json.load(open(rep)) for l in c.get("line_data_list", [])}
    note = "retrained on training repositories" if os.environ.get("CS_ML_MODEL") else "trained on CredData"
    return f"CredSweeper 1.20.2 ({note})", flag


def trufflehog(work, tools):
    exe = os.path.join(tools, "bench", "bin", "trufflehog")
    out = _run([exe, "filesystem", work, "--json", "--no-verification", "--no-update"]).stdout
    flag = set()
    for l in out.splitlines():
        try:
            fs = json.loads(l)["SourceMetadata"]["Data"]["Filesystem"]
        except (ValueError, KeyError):
            continue
        flag.add((_rel(fs["file"], work), int(fs.get("line") or 1)))
    return f"TruffleHog {_ver([exe, '--version'])}", flag


def betterleaks(work, tools):
    rep = work + "-betterleaks.json"; exe = os.path.join(tools, "bench", "bin", "betterleaks")
    _run([exe, "dir", work, "-f", "json", "-r", rep, "--no-banner", "--exit-code", "0", "--max-target-megabytes", "50"])
    return f"Betterleaks {_ver([exe, 'version'])}", {(_rel(f["File"], work), ln) for f in json.load(open(rep))
                                                     for ln in range(f["StartLine"], f["EndLine"] + 1)}


def kingfisher(work, tools):
    rep = work + "-kingfisher.json"; exe = os.path.join(tools, "bench", "bin", "kingfisher")
    _run([exe, "scan", work, "--no-validate", "--no-update-check", "--no-dedup", "-q", "-f", "json", "-o", rep])
    d = json.load(open(rep))
    return f"Kingfisher {_ver([exe, '--version'])}", {(_rel(x["finding"]["path"], work), int(x["finding"]["line"]))
                                                     for x in d.get("findings", [])}


ALL = {"gitleaks": gitleaks, "detect-secrets": detect_secrets, "credsweeper": credsweeper,
       "trufflehog": trufflehog, "betterleaks": betterleaks, "kingfisher": kingfisher}
