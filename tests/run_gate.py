"""Interface-gate runner: executes every case in tests/interface_gate.json against generated fixtures.

Usage:  python tests/run_gate.py [--fixtures-root DIR] [--include-git]
Default DIR: $VG_DATA_ROOT/fixtures/interface_gate (create it with fixtures/make_fixtures.py).

Formal acceptance per case (from the spec):
  pass               exit 0 and no ERROR line
  pass_with_warning  exit 0, no ERROR line, and the required warning text printed
  fail               exit 1 and at least one ERROR line naming the fault
  ignored (R-1)      only with --include-git: `git check-ignore -- <path>` once per path, exit 0 and
                     stdout exactly the path. Without the flag R-1 is MANUAL_NOT_RUN and never passes.
The proposed diagnostic check id is reported for information only; it is not a formal criterion.

Exit status: 0 = gate passed; 2 = every validator case behaved as stated but R-1 was not run;
1 = at least one case did not behave as stated."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VALIDATORS = {f"C{i}": REPO / "validators" / f"validate_c{i}.py" for i in range(1, 5)}
ERR_RE = re.compile(r"^ERROR \[([^\]]+)\]", re.M)
WARN_RE = re.compile(r"^WARN \[([^\]]+)\]", re.M)


def _git_case(path):
    p = subprocess.run(["git", "check-ignore", "--", path], cwd=REPO, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    ok = p.returncode == 0 and lines == [path]
    return ("PASS" if ok else "FAIL"), p.returncode, f"exit {p.returncode}, stdout {lines}"


def evaluate(spec, fixtures_root, include_git=False):
    results = []
    root = Path(fixtures_root)
    for e in spec["entries"]:
        for case in e.get("cases") or [e]:
            expected = case.get("expected", e["expected"])
            res = {"case_id": case["id"], "entry_id": e["id"], "outcome": expected["outcome"], "exit_code": None,
                   "error_ids": [], "warn_ids": [], "diagnostic_match": None, "output": "", "detail": ""}
            if e["kind"] == "repo_ignore":
                if include_git:
                    res["status"], res["exit_code"], res["detail"] = _git_case(case["path"])
                else:
                    res["status"], res["detail"] = "MANUAL_NOT_RUN", "R-1 needs --include-git (run by the repository owner)"
                results.append(res)
                continue
            case_dir = root / case["id"]
            try:
                inv = json.loads((case_dir / "invoke.json").read_text(encoding="utf-8"))
            except OSError as ex:
                res.update(status="FAIL", detail=f"fixture missing: {ex}")
                results.append(res)
                continue
            args = [a if a.startswith("--") else str(case_dir / a) for a in inv["args"]]
            p = subprocess.run([sys.executable, "-I", "-B", str(VALIDATORS[inv["validator"]]), *args],
                               capture_output=True, text=True)
            out = p.stdout + p.stderr
            res.update(exit_code=p.returncode, output=out, error_ids=ERR_RE.findall(out), warn_ids=WARN_RE.findall(out))
            want_ids = e.get("proposed", {}).get("check_ids", [])
            if want_ids:
                res["diagnostic_match"] = set(want_ids) <= set(res["error_ids"])
            o = expected["outcome"]
            if "Traceback" in out:
                ok, why = False, "validator crashed"
            elif o == "pass":
                ok, why = p.returncode == 0 and not res["error_ids"], "expected exit 0 with no ERROR"
            elif o == "pass_with_warning":
                text = e["warning"]["required_text"]
                ok = p.returncode == 0 and not res["error_ids"] and bool(res["warn_ids"]) and text in out
                why = f"expected exit 0, no ERROR, and warning '{text}'"
            else:
                ok, why = p.returncode == 1 and bool(res["error_ids"]), "expected exit 1 with an ERROR naming the fault"
            res["status"] = "PASS" if ok else "FAIL"
            res["detail"] = "" if ok else f"{why}; got exit {p.returncode}, errors {res['error_ids']}"
            results.append(res)
    return results


def overall(results):
    if any(r["status"] == "FAIL" for r in results):
        return "FAILED"
    if any(r["status"] == "MANUAL_NOT_RUN" for r in results):
        return "NOT_PASSED_R1_MANUAL"
    return "PASSED"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the VisionGuard interface gate.")
    ap.add_argument("--fixtures-root", default=None)
    ap.add_argument("--include-git", action="store_true", help="also run R-1 (git check-ignore); repository owner only")
    a = ap.parse_args(argv)
    root = a.fixtures_root or (str(Path(os.environ["VG_DATA_ROOT"]) / "fixtures" / "interface_gate")
                               if os.environ.get("VG_DATA_ROOT") else None)
    if not root or not Path(root).is_dir():
        print("ERROR: fixtures not found; run fixtures/make_fixtures.py and pass --fixtures-root or set VG_DATA_ROOT")
        return 1
    spec = json.loads((REPO / "tests" / "interface_gate.json").read_text(encoding="utf-8"))
    results = evaluate(spec, root, a.include_git)
    for r in results:
        diag = "" if r["diagnostic_match"] is None else ("  diag:ok" if r["diagnostic_match"] else "  diag:MISSING")
        print(f"{r['status']:<15} {r['case_id']:<16} expect {r['outcome']:<18} exit {r['exit_code']!s:<5} "
              f"errors {','.join(sorted(set(r['error_ids']))) or '-'}{diag}  {r['detail']}")
    counts = {s: sum(r["status"] == s for r in results) for s in ("PASS", "FAIL", "MANUAL_NOT_RUN")}
    verdict = overall(results)
    print(f"\n{len(results)} executable cases from {len(spec['entries'])} gate rows: "
          f"{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['MANUAL_NOT_RUN']} MANUAL_NOT_RUN")
    print({"PASSED": "GATE PASSED", "FAILED": "GATE FAILED",
           "NOT_PASSED_R1_MANUAL": "GATE NOT PASSED: every validator case behaved as stated, but R-1 is MANUAL_NOT_RUN"}[verdict])
    return {"PASSED": 0, "FAILED": 1, "NOT_PASSED_R1_MANUAL": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
