#!/usr/bin/env python3
"""One-command reproduction.

  python run_all.py                 verify inputs, run the pipeline, check results
  python run_all.py --paper ../Paper   also copy figures into the paper folder and
                                       compile manuscript_SEPS.pdf and supplementary.pdf
                                       (needs pdflatex + bibtex)

Steps
  1. verify_data.py   - embedded inputs match data/sources and the grading rules
  2. dss_hormuz.py    - full pipeline (fixed seed 2026), writes results/ and figures/
  3. compare results/summary.json with expected/summary.json (headline numbers)
  4. optional: copy figures/*.png to the paper folder and build the PDF
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is required (3.12+ recommended); "
             f"this is Python {sys.version.split()[0]}.")


def _check_packages():
    """Stop early with a clear message if a required package is missing."""
    missing = []
    for mod in ("numpy", "pandas", "scipy", "matplotlib"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        req = "requirements.txt" if sys.version_info >= (3, 12) else "requirements-py310-311.txt"
        sys.exit(f"Missing package(s): {', '.join(missing)}.\n"
                 f"Install them with:  {os.path.basename(sys.executable)} -m pip install -r {req}")


def run(cmd, cwd=HERE):
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"step failed: {' '.join(cmd)}")


def compare_summary() -> bool:
    exp_p = os.path.join(HERE, "expected", "summary.json")
    got_p = os.path.join(HERE, "results", "summary.json")
    if not os.path.exists(exp_p):
        print("no expected/summary.json; skipping comparison")
        return True
    with open(exp_p, encoding="utf-8") as f:
        exp = json.load(f)
    with open(got_p, encoding="utf-8") as f:
        got = json.load(f)
    diff = []

    def walk(a, b, path=""):
        if isinstance(a, dict):
            for k in a:
                if k not in b:
                    diff.append(path + "/" + k + " missing")
                else:
                    walk(a[k], b[k], path + "/" + k)
        elif isinstance(a, list):
            if len(a) != len(b):
                diff.append(path + " length")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, f"{path}[{i}]")
        elif isinstance(a, float):
            if abs(a - b) > 1e-6 * max(1.0, abs(a)):
                diff.append(f"{path}: expected {a}, got {b}")
        elif a != b:
            diff.append(f"{path}: expected {a}, got {b}")

    walk(exp, got)
    if diff:
        print("Results differ from expected/summary.json:")
        for d in diff[:30]:
            print("  ", d)
        return False
    print("results/summary.json matches expected/summary.json")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", help="path to the Paper folder to refresh figures and compile")
    a = ap.parse_args()

    _check_packages()
    run([sys.executable, "verify_data.py"])
    run([sys.executable, "dss_hormuz.py"])
    ok = compare_summary()

    if a.paper:
        paper = os.path.abspath(a.paper)
        mains = [m for m in ("manuscript_SEPS", "manuscript")
                 if os.path.isfile(os.path.join(paper, m + ".tex"))]
        if not mains:
            sys.exit(f"--paper: no manuscript_SEPS.tex or manuscript.tex in {paper}")
        docs = [mains[0]] + (["supplementary"] if os.path.isfile(
            os.path.join(paper, "supplementary.tex")) else [])
        for f in glob.glob(os.path.join(HERE, "figures", "*.png")):
            shutil.copy2(f, paper)
        print(f"copied figures to {paper}")
        if not (shutil.which("pdflatex") and shutil.which("bibtex")):
            print("pdflatex/bibtex not found on PATH (install MiKTeX or TeX Live); "
                  "figures were copied but the PDF was not compiled.")
            sys.exit(0 if ok else 1)
        for doc in docs:
            for cmd in (["pdflatex", "-interaction=nonstopmode", doc + ".tex"],
                        ["bibtex", doc],
                        ["pdflatex", "-interaction=nonstopmode", doc + ".tex"],
                        ["pdflatex", "-interaction=nonstopmode", doc + ".tex"]):
                subprocess.run(cmd, cwd=paper, stdout=subprocess.DEVNULL)
            print("compiled", os.path.join(paper, doc + ".pdf"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
