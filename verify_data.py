#!/usr/bin/env python3
"""Check every numeric input embedded in dss_hormuz.py against the source tables
in data/ and data/sources/, and recompute the derived anchors from raw values.

Usage:  python verify_data.py        (exit code 0 = all checks pass)

Checks
  1. RESERVES  == World Bank FI.RES.TOTL.MO 2024, rounded to 2 dp
  2. OIL_DEP   == max(0, 1 - production / consumption), Energy Institute 2024, 2 dp
  3. EVI       == CDP 2024 triennial review EVI, 1 dp
  4. INFORM, NDGAIN == data/sources/external_indices.csv
  5. DISTRESS  == data/sources/distress_status_2026-03-31.csv
  6. IMF quotas == data/sources/imf_quotas_sdr_millions.csv
  7. e1 / e5 / e2 cells of the graded matrix follow the mechanical rules
  8. Coding matrices == data/graded_t2.csv, graded_t3.csv
  9. Anchors in the data templates (cpi_panel_template.csv, realised_h2_template.csv)
     == OIL_DEP, RESERVES
"""
from __future__ import annotations
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "sources")
DAT = os.path.join(HERE, "data")


def load_model():
    """Execute the data section of dss_hormuz.py without running the pipeline."""
    code = open(os.path.join(HERE, "dss_hormuz.py"), encoding="utf-8").read()
    ns = {"__name__": "verify", "__file__": os.path.join(HERE, "dss_hormuz.py")}
    exec(code.split("def _ahp_matrix")[0], ns)
    return ns


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


FAIL = []


def check(label, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {label}{(' - ' + detail) if detail and not ok else ''}")
    if not ok:
        FAIL.append(label)


def main() -> int:
    m = load_model()
    C = m["COUNTRIES"]
    print("Verifying embedded inputs against data/sources ...")

    r = {x["country"]: x for x in rows(os.path.join(SRC, "reserves_months_of_imports_worldbank.csv"))}
    bad = [c for c in C if round(float(r[c]["y2024"]), 2) != m["RESERVES"][c]]
    check("RESERVES = World Bank 2024 (2 dp)", not bad, ",".join(bad))

    o = {x["country"]: x for x in rows(os.path.join(SRC, "oil_production_consumption_energy_institute_2024.csv"))}
    bad = []
    for c in C:
        p, q = float(o[c]["oil_production_twh_2024"]), float(o[c]["oil_consumption_twh_2024"])
        if round(max(0.0, 1 - p / q), 2) != m["OIL_DEP"][c]:
            bad.append(c)
    check("OIL_DEP = max(0, 1 - prod/cons), recomputed (2 dp)", not bad, ",".join(bad))

    e = {x["country"]: x for x in rows(os.path.join(SRC, "evi_cdp_2024_triennial_review.csv"))}
    bad = [c for c in C if round(float(e[c]["evi_2024"]), 1) != m["EVI"][c]]
    check("EVI = CDP 2024 review (1 dp)", not bad, ",".join(bad))

    x = {r_["country"]: r_ for r_ in rows(os.path.join(SRC, "external_indices.csv"))}
    bad = [c for c in C if float(x[c]["inform_risk_2026"]) != m["INFORM"][c]
           or float(x[c]["ndgain_vulnerability_2023"]) != m["NDGAIN"][c]]
    check("INFORM and ND-GAIN = external_indices.csv", not bad, ",".join(bad))

    d = {r_["country"]: r_["status"] for r_ in rows(os.path.join(SRC, "distress_status_2026-03-31.csv"))}
    bad = [c for c in C if d.get(c) != m["DISTRESS"][c]]
    check("DISTRESS = distress_status_2026-03-31.csv", not bad, ",".join(bad))

    qt = {r_["country"]: float(r_["quota_sdr_mn"]) for r_ in rows(os.path.join(SRC, "imf_quotas_sdr_millions.csv"))}
    check("IMF quotas = imf_quotas_sdr_millions.csv", qt == m["IMF_QUOTA_SDRMN"])

    ch = m["CHANNELS"]
    G = m["GRADED_T2"]
    g1 = lambda v: 1.0 if v > 0.66 else (0.5 if v >= 0.33 else 0.0)
    g5 = lambda v: 1.0 if v < 3.0 else (0.5 if v < 5.0 else 0.0)
    e2map = {"deep": 1.0, "mild": 0.5, "none": 0.0}
    bad = []
    for i, c in enumerate(C):
        if G[i, ch.index("e1")] != g1(m["OIL_DEP"][c]):
            bad.append(c + ":e1")
        if G[i, ch.index("e5")] != g5(m["RESERVES"][c]) or m["GRADED_T3"][c]["e5"] != g5(m["RESERVES"][c]):
            bad.append(c + ":e5")
        if G[i, ch.index("e2")] != e2map[m["DISTRESS"][c]]:
            bad.append(c + ":e2")
    check("e1, e5, e2 cells follow the mechanical grading rules", not bad, ",".join(bad))

    t2 = {r_["country"]: r_ for r_ in rows(os.path.join(DAT, "graded_t2.csv"))}
    bad = [c for i, c in enumerate(C) if [float(t2[c][k]) for k in ch] != list(G[i])]
    check("Graded t2 matrix = data/graded_t2.csv", not bad, ",".join(bad))

    t3 = {r_["country"]: r_ for r_ in rows(os.path.join(DAT, "graded_t3.csv"))}
    bad = [c for c in C if any(float(t3[c][k]) != m["GRADED_T3"][c][k] for k in ("e1", "e2", "e5", "e6"))]
    check("Graded t3 matrix = data/graded_t3.csv", not bad, ",".join(bad))

    bad = sorted({r_["country"] for r_ in rows(os.path.join(DAT, "cpi_panel_template.csv"))
                  if float(r_["oildep"]) != m["OIL_DEP"][r_["country"]]
                  or float(r_["reserves"]) != m["RESERVES"][r_["country"]]})
    check("cpi_panel_template.csv anchors = OIL_DEP, RESERVES", not bad, ",".join(bad))

    rh = {r_["country"]: r_ for r_ in rows(os.path.join(DAT, "realised_h2_template.csv"))}
    bad = [c for c in C if float(rh[c]["pre_reserves"]) != m["RESERVES"][c]]
    check("realised_h2_template.csv pre_reserves = RESERVES", not bad, ",".join(bad))


    print()
    if FAIL:
        print(f"{len(FAIL)} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
