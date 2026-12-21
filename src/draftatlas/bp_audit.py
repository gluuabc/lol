"""Local-only paired replay. Run python -m draftatlas.bp_audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .config import ROOT, Paths

BASE = "8ba4bcad319353db104dad3263edb0c765f747d1"


def run(cmd, cwd, env, capture=False):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def rates(report, prefix=""):
    result = {}
    for k in (1, 3, 5):
        result[f"top{k}"] = 100 * report[f"{prefix}top{k}"] / report["n"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latest", type=int, default=50)
    p.add_argument("--train", type=int, default=80)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if min(a.latest, a.train, a.samples, a.workers) < 1:
        p.error("Positive counts required")
    paths = Paths.load()
    paths.guard()
    env = dict(os.environ, STL_DATA_DIR=str(paths.source), STL_OUTPUT_DIR=str(paths.output))
    env["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    run([sys.executable, "-m", "pytest", "tests/", "-q", "-rs"], ROOT, env)
    out = paths.output / "reports" / "bp_audit"
    out.mkdir(parents=True, exist_ok=True)
    common = ["replay", "--latest", str(a.latest), "--workers", str(a.workers)]
    jobs = {
        "full_draft": common + ["--samples", str(a.samples)],
        "ban_model": common + ["--train", str(a.train)],
        "series_plan": common + ["--train", str(a.train), "--samples", str(a.samples)],
    }
    results = {}
    with tempfile.TemporaryDirectory(prefix="bp-audit-") as tmp:
        old = Path(tmp) / "baseline"
        run(["git", "worktree", "add", "--detach", str(old), BASE], ROOT, env)
        try:
            for label, root in (("before", old), ("after", ROOT)):
                e = dict(env, PYTHONPATH=str(root / "src"))
                results[label] = {}
                for module, args in jobs.items():
                    raw = run([sys.executable, "-m", "draftatlas." + module, *args],
                              root, e, capture=True)
                    value = json.loads(raw)
                    results[label][module] = value
                    (out / f"{label}_{module}.json").write_text(json.dumps(value, indent=2))
        finally:
            run(["git", "worktree", "remove", "--force", str(old)], ROOT, env)
    comparisons = {}
    for module, key, prefix in [
        ("full_draft", "overall", ""), ("full_draft", "pick", ""),
        ("full_draft", "ban", ""), ("series_plan", "all_actions", "series_")]:
        b, c = (results[v][module][key] for v in ("before", "after"))
        if b["n"] != c["n"] or not b["n"]:
            raise ValueError(f"Unmatched decision counts: {module}/{key}")
        before, after = rates(b, prefix), rates(c, prefix)
        comparisons[module + "/" + key] = dict(n=b["n"], before=before, after=after,
            delta_pp={k: after[k]-before[k] for k in before})
    report = dict(baseline=BASE, current=run(["git","rev-parse","HEAD"],ROOT,env,True).strip(),
                  settings=vars(a), comparisons=comparisons,
                  limitation="Same chronological windows and seeds; aggregate counts do not independently prove identical decision IDs.")
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
