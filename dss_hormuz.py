#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dss_hormuz.py
=============
Complete, single-file implementation and reproducibility script for:

    "Weight-Free Triage of Emergency Support for Import-Dependent Developing
     Economies in the 2026 Strait of Hormuz Shock"

Running this file from the repository root reproduces every number, table and
figure in the manuscript:

    $ python dss_hormuz.py          (or: python run_all.py, which also verifies inputs)

Pipeline (end to end):
  1. Embedded calibrated dataset for eighteen import-dependent economies (graded
     matrix, numeric anchors, distress status, stage-activation schedule, AHP
     pairwise matrix, channel persistence vector). Every value is checked against
     the source tables in data/sources by verify_data.py.
  2. Weights: equal, Shannon entropy, AHP principal eigenvector (+ consistency ratio).
  3. Stage scores, rankings, TOPSIS, static composite, Spearman correlations.
  4. Weight-free set operations: high-risk sets, resilience complements, the
     pairwise menu, the priority core F(e1) cap F(e5), and the reserve-cutoff panel.
     The oil filter removes oil-resilient but reserve-thin economies from the core.
  5. Scarring: a per-channel persistence vector rho_j and a country scarring score
     that formalises the easing-versus-scarring distinction.
  6. Robustness: rank bootstrap (sampling the weighting choice and re-coding
     borderline cells), set-membership bootstrap (perturbing thresholds), activation-schedule and persistence
     sensitivity, sample composition (leave-k-out, add-in), e6 and e7 diagnostics,
     concordance with sovereign-distress status, and
     benchmarking against INFORM, EVI and ND-GAIN.
  7. Auditable costing of the financing core from IMF quotas.
  8. The pre-registered realised-outcome test runs only on a user-supplied file
     (data/realised_h2.csv) and is reported for both the registered and the revised
     core. The transmission regression is deferred; it runs only on a user-supplied
     panel (data/cpi_panel.csv). No outcome or inflation values are embedded.
  9. Figures (PNG, LaTeX math) -> figures/ ; numerical outputs -> results/.

Dependencies: numpy, pandas, matplotlib, scipy (see requirements.txt).
Deterministic: all stochastic steps are seeded (SEED).
"""

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Circle, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, rankdata

# --------------------------------------------------------------------------- #
#  Paths and global configuration                                             #
# --------------------------------------------------------------------------- #
SEED = 2026
ROOT = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(ROOT, "data")
PANEL_CSV = os.path.join(DATA_DIR, "cpi_panel.csv")
for d in (FIG_DIR, RES_DIR, DATA_DIR):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 0.8,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})


def _save(fig, name):
    """Write a figure as a 600-dpi PNG and close it."""
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))
    plt.close(fig)

DB, RED, TEAL = "#15539E", "#BE2828", "#1B8A7A"
ORANGE, GREEN, GRAY, LGRAY = "#D98A1E", "#2E7D43", "#9A9A9A", "#D9D9D9"

# --------------------------------------------------------------------------- #
#  1. Embedded calibrated dataset (single source of truth)                    #
# --------------------------------------------------------------------------- #
CHANNELS = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
CHAN_TEX = [r"$e_1$", r"$e_2$", r"$e_3$", r"$e_4$", r"$e_5$", r"$e_6$", r"$e_7$"]
CHAN_LONG = ["Oil", "Debt", "Remit", "Food", "FX", "Infl", "Gas"]

# Eighteen import-dependent / Gulf-exposed developing economies with GENUINELY
# VARYING oil-import dependence. The original eight are retained verbatim; ten are
# appended. Crucially, e1 variation comes from domestic oil PRODUCTION (net
# producers score below the high-risk threshold), not from the primary-energy mix:
# India and the Philippines import ~85-93% of their crude and so remain oil-import
# dependent, whereas Ghana, Nigeria and Angola (net exporters), and Egypt and
# Bolivia (substantial domestic production) score below it. This is what lets the
# oil filter F(e1) re-order the FX-reserve set F(e5) rather than reduce to it.
COUNTRIES = ["Pakistan", "Egypt", "Sri Lanka", "Bangladesh", "Nepal", "Jordan",
             "Ethiopia", "Zambia",
             "India", "Morocco", "Philippines", "Kenya", "Tunisia", "Ghana",
             "Nigeria", "Angola", "Bolivia", "Vietnam"]
SHORT = {"Pakistan": "PAK", "Egypt": "EGY", "Sri Lanka": "LKA", "Bangladesh": "BGD",
         "Nepal": "NPL", "Jordan": "JOR", "Ethiopia": "ETH", "Zambia": "ZMB",
         "India": "IND", "Morocco": "MAR", "Philippines": "PHL", "Kenya": "KEN",
         "Tunisia": "TUN", "Ghana": "GHA", "Nigeria": "NGA", "Angola": "AGO",
         "Bolivia": "BOL", "Vietnam": "VNM"}

# Graded high-risk matrix at the blockade stage t2 (rows=countries, cols=channels)
# {0 none, 0.5 elevated, 1 high}. New rows are calibrated to public structural
# characteristics (IEA/EIA energy mix; IMF reserve cover and programme status;
# World Bank-KNOMAD remittances; FAO cereal dependency). The e1 and e5 columns
# below are re-derived mechanically from the numeric anchors
# OIL_DEP and RESERVES (see the grading block after DISTRESS), and the e2 column
# from DISTRESS. The literals below already equal those derived values, so the
# matrix reads the same before and after the mechanical grading.
GRADED_T2 = np.array([
    [1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.5],   # Pakistan
    [0.0, 0.5, 0.5, 1.0, 0.5, 1.0, 0.0],   # Egypt        (Zohr gas + domestic crude -> oil-resilient)
    [1.0, 1.0, 0.5, 0.5, 1.0, 0.5, 0.5],   # Sri Lanka
    [1.0, 0.5, 0.0, 0.0, 0.5, 1.0, 0.5],   # Bangladesh
    [1.0, 0.5, 1.0, 0.0, 0.0, 0.5, 0.0],   # Nepal
    [1.0, 0.5, 1.0, 1.0, 0.0, 0.5, 1.0],   # Jordan
    [1.0, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0],   # Ethiopia
    [1.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0],   # Zambia
    # --- appended economies (oil-import dependence genuinely varies) ---
    [1.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.5],   # India       (imports ~88% crude; huge reserves)
    [1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 0.5],   # Morocco     (no domestic oil; major cereal importer)
    [1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.5],   # Philippines (imports ~93% oil; high remittances; reserve-rich)
    [1.0, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0],   # Kenya       (oil-importer; elevated debt)
    [1.0, 1.0, 0.0, 1.0, 0.5, 1.0, 0.5],   # Tunisia     (mostly imported; debt distress; cereal importer)
    [0.0, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0],   # Ghana       (Jubilee/TEN producer; post-default)
    [0.0, 0.0, 0.5, 0.5, 0.0, 1.0, 0.0],   # Nigeria     (net oil exporter; reserve-comfortable)
    [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],   # Angola      (net oil exporter; oil-backed debt)
    [0.5, 1.0, 0.0, 0.5, 1.0, 0.5, 0.0],   # Bolivia     (gas producer; reserve-critical)
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0],   # Vietnam     (domestic oil/gas; rice exporter)
])
assert GRADED_T2.shape == (len(COUNTRIES), len(CHANNELS))

# Graded matrix at the re-routing stage t3 (active channels e1,e2,e5,e6). Oil price
# relief eases e1 to 0.5; balance-sheet channels (e2,e5) and inflation (e6) persist.
GRADED_T3 = {
    "Pakistan":   dict(e1=0.5, e2=1.0, e5=1.0, e6=1.0),
    "Egypt":      dict(e1=0.5, e2=0.5, e5=0.5, e6=1.0),
    "Sri Lanka":  dict(e1=0.5, e2=1.0, e5=1.0, e6=0.5),
    "Bangladesh": dict(e1=0.5, e2=0.5, e5=0.5, e6=1.0),
    "Nepal":      dict(e1=0.5, e2=0.5, e5=0.0, e6=0.5),
    "Jordan":     dict(e1=0.5, e2=0.5, e5=0.0, e6=0.5),
    "Ethiopia":   dict(e1=0.5, e2=1.0, e5=1.0, e6=1.0),
    "Zambia":     dict(e1=0.5, e2=1.0, e5=0.5, e6=1.0),
    "India":      dict(e1=0.5, e2=0.0, e5=0.0, e6=0.5),
    "Morocco":    dict(e1=0.5, e2=0.5, e5=0.0, e6=0.5),
    "Philippines":dict(e1=0.5, e2=0.0, e5=0.0, e6=0.5),
    "Kenya":      dict(e1=0.5, e2=0.5, e5=0.5, e6=0.5),
    "Tunisia":    dict(e1=0.5, e2=1.0, e5=0.5, e6=1.0),
    "Ghana":      dict(e1=0.5, e2=1.0, e5=1.0, e6=1.0),
    "Nigeria":    dict(e1=0.5, e2=0.0, e5=0.0, e6=1.0),
    "Angola":     dict(e1=0.5, e2=0.0, e5=0.0, e6=1.0),
    "Bolivia":    dict(e1=0.5, e2=1.0, e5=1.0, e6=0.5),
    "Vietnam":    dict(e1=0.5, e2=0.0, e5=1.0, e6=0.5),
}

# Structural anchors (Supplementary Table S2). Both series are public and were available before
# the t2 cut-off (31 March 2026), i.e. they are what a decision-maker could have used.
# RESERVES: total reserves in months of imports, 2024 (World Bank WDI indicator
#   FI.RES.TOTL.MO, built from IMF International Financial Statistics; api.worldbank.org,
#   retrieved 2026-12-09). 2024 is the latest complete year published before the cut-off.
RESERVES = {"Pakistan": 2.85, "Egypt": 4.54, "Sri Lanka": 2.87, "Bangladesh": 3.07,
            "Nepal": 12.97, "Jordan": 7.79, "Ethiopia": 1.78, "Zambia": 3.29,
            "India": 7.52, "Morocco": 5.26, "Philippines": 7.34, "Kenya": 3.99,
            "Tunisia": 4.50, "Ghana": 2.61, "Nigeria": 7.21, "Angola": 5.51,
            "Bolivia": 1.81, "Vietnam": 2.37}
# OIL_DEP: net oil-import share of consumption, 2024 = max(0, 1 - production /
#   consumption), crude and products, from the Energy Institute Statistical Review of
#   World Energy 2025 (oil production and consumption in TWh, via Our World in Data
#   grapher series oil-production-by-country / oil-consumption-by-country, retrieved
#   2026-12-09). Net exporters (Ghana, Nigeria, Angola) are floored at 0.
OIL_DEP = {"Pakistan": 0.79, "Egypt": 0.24, "Sri Lanka": 1.00, "Bangladesh": 0.97,
           "Nepal": 1.00, "Jordan": 1.00, "Ethiopia": 1.00, "Zambia": 1.00,
           "India": 0.88, "Morocco": 1.00, "Philippines": 1.00, "Kenya": 1.00,
           "Tunisia": 0.71, "Ghana": 0.00, "Nigeria": 0.00, "Angola": 0.00,
           "Bolivia": 0.56, "Vietnam": 0.73}
# FOOD_SHARE: food-and-energy CPI weight used to band e6. Pakistan and Ghana are
#   taken from the national CPI baskets: Pakistan = PBS national CPI (2015-16 base),
#   food 34.58% plus electricity, gas, LPG, solid and motor fuels (urban 39.9%,
#   rural 52.3%, national about 45%); Ghana = GSS CPI food weight 42.7% alone, a
#   lower bound once energy items are added. Other values are rounded approximations.
FOOD_SHARE = {"Pakistan": 0.45, "Egypt": 0.40, "Sri Lanka": 0.30, "Bangladesh": 0.40,
              "Nepal": 0.30, "Jordan": 0.30, "Ethiopia": 0.45, "Zambia": 0.40,
              "India": 0.30, "Morocco": 0.40, "Philippines": 0.40, "Kenya": 0.35,
              "Tunisia": 0.40, "Ghana": 0.43, "Nigeria": 0.40, "Angola": 0.45,
              "Bolivia": 0.35, "Vietnam": 0.30}

# Sovereign-distress status at the t2 cut-off (31 March 2026), assigned by a
# severity rule (Supplementary Table S4; per-country sources in Supplementary Table S5):
#   deep = sovereign default or distressed restructuring since 2020, OR loss of
#          international bond-market access at the cut-off by a sovereign that has
#          issued international bonds before (never-issuers such as Bangladesh and
#          Nepal are not treated as having lost access);
#   mild = active or precautionary IMF arrangement, or a programme under
#          negotiation, without default and with market access;
#   none = neither.
# Pakistan is 'deep' because it had
# not issued an international bond since 2021/22 at the cut-off (re-entry on
# 17 April 2026, after the cut-off).
DISTRESS = {"Pakistan": "deep", "Egypt": "mild", "Sri Lanka": "deep",
            "Bangladesh": "mild", "Nepal": "mild", "Jordan": "mild",
            "Ethiopia": "deep", "Zambia": "deep", "India": "none",
            "Morocco": "mild", "Philippines": "none", "Kenya": "mild",
            "Tunisia": "deep", "Ghana": "deep", "Nigeria": "none",
            "Angola": "none", "Bolivia": "deep", "Vietnam": "none"}

# e2 (external debt) is assigned MECHANICALLY from the distress status above, so
# that the coded cells follow the rubric (Supplementary Table S4) exactly: deep -> 1.0, mild -> 0.5,
# none -> 0.0. The same status drives e2 at t3 (rho_e2 = 1).
E2_FROM_DISTRESS = {"deep": 1.0, "mild": 0.5, "none": 0.0}
_E2 = CHANNELS.index("e2")
for _i, _c in enumerate(COUNTRIES):
    GRADED_T2[_i, _E2] = E2_FROM_DISTRESS[DISTRESS[_c]]
    GRADED_T3[_c]["e2"] = E2_FROM_DISTRESS[DISTRESS[_c]]

# e1 and e5 are read MECHANICALLY off the numeric anchors above (no judgement):
#   e1: oil-import share > 0.66 -> 1; 0.33-0.66 -> 0.5; below 0.33 -> 0.
#   e5: reserve cover < 3 months -> 1; 3 to < 5 -> 0.5; 5 or more -> 0.
# e5 persists unchanged into t3 (balance-sheet channel); e1 at t3 follows the
# stage rule in GRADED_T3 (oil-price relief), so only e5 is copied forward.
def _grade_e1(x): return 1.0 if x > 0.66 else (0.5 if x >= 0.33 else 0.0)
def _grade_e5(x): return 1.0 if x < 3.0 else (0.5 if x < 5.0 else 0.0)
_E1, _E5 = CHANNELS.index("e1"), CHANNELS.index("e5")
for _i, _c in enumerate(COUNTRIES):
    GRADED_T2[_i, _E1] = _grade_e1(OIL_DEP[_c])
    GRADED_T2[_i, _E5] = _grade_e5(RESERVES[_c])
    GRADED_T3[_c]["e5"] = _grade_e5(RESERVES[_c])

# Channel persistence rho_j in [0,1]: fraction of t2 exposure that survives to
# re-routing (t3). Price-driven channels ease; balance-sheet channels scar.
PERSIST = {"e1": 0.30, "e2": 1.00, "e3": 0.50, "e4": 0.30,
           "e5": 1.00, "e6": 0.60, "e7": 0.30}

# Stage-activation schedule (1 = active). Justified in the manuscript; alternative
# schedules are stress-tested by schedule_sensitivity().
STAGE_ACTIVE = {
    "t0": [1, 1, 0, 0, 0, 1, 1],   # pre-war
    "t1": [1, 1, 0, 0, 1, 1, 1],   # strikes
    "t2": [1, 1, 1, 1, 1, 1, 1],   # blockade
    "t3": [1, 1, 0, 0, 1, 1, 0],   # re-routing
}

# Observed Brent path (US$/bbl), 27 Feb - 19 Jun 2026 (contemporaneous reporting)
BRENT_LABELS = ["27 Feb", "2 Mar", "8 Mar", "9 Mar", "19 Mar", "23 Mar", "27 Mar",
                "8 Apr", "18 Apr", "29 Apr", "30 Apr", "8 May", "20 May", "19 Jun"]
BRENT_VALS = [73, 80, 103, 118, 109, 102, 114, 96, 108, 118, 114, 110, 95, 81]
BRENT_INTRADAY = (10, 126.41)

OIL_THR = 0.66        # high-risk oil-dependence threshold
FX_CUTOFF = 3.0       # baseline reserve-cover cutoff (months) for F(e5)


# --------------------------------------------------------------------------- #
#  1c. External composite indices for benchmarking                            #
# --------------------------------------------------------------------------- #
# Published-scale structural vulnerability indices used ONLY to benchmark the
# ROUTING against established scalar instruments. Values are on each index's
# native scale (higher = more vulnerable) and are used for RANK comparison and
# routing-disagreement analysis, not as inputs to the framework.
#
# PROVENANCE / STATUS: all three are the published values, transcribed from the
# releases below (exact sources and dates in the comment above each dictionary):
#   INFORM : INFORM Risk Index 2026 (EC JRC/DRMKC), 0-10, higher = higher risk
#   EVI    : Economic Vulnerability Index, Guillaumont-style (CDP/UN-DESA), higher = worse
#   NDGAIN : ND-GAIN Country Index, vulnerability component (Univ. of Notre Dame),
#            higher = more vulnerable (we use the vulnerability sub-score so that
#            "higher = worse" matches the other two)
# INFORM Risk Index 2026 (EC-JRC/DRMKC; 2026 edition, data year 2025), headline
# risk score 0-10. Checked 2026-12-12 against the official JRC workbook
# INFORM_Risk_2026_v072.xlsx (release 31 March 2026, v0.7.2), sheet
# "INFORM Risk 2026 (a-z)", column INFORM RISK: all 18 values agree.
INFORM = {"Pakistan": 6.6, "Egypt": 5.0, "Sri Lanka": 4.2, "Bangladesh": 6.2,
          "Nepal": 4.9, "Jordan": 4.4, "Ethiopia": 7.0, "Zambia": 5.5,
          "India": 5.3, "Morocco": 4.1, "Philippines": 5.3, "Kenya": 6.2,
          "Tunisia": 3.5, "Ghana": 4.6, "Nigeria": 7.1, "Angola": 6.0,
          "Bolivia": 4.6, "Vietnam": 4.0}
# UN-CDP Economic and Environmental Vulnerability Index (EVI), 2024 triennial review
# (0-100, higher = more vulnerable), sheet "2024" of the CDP Secretariat's official
# triennial review dataset 2000-2024 (ldc_data.xlsx, policy.desa.un.org LDC Data page),
# transcribed 2026-12-09 and rounded to one decimal.
EVI = {"Pakistan": 29.4, "Egypt": 16.3, "Sri Lanka": 23.9, "Bangladesh": 21.9,
       "Nepal": 29.7, "Jordan": 29.6, "Ethiopia": 36.9, "Zambia": 39.8,
       "India": 25.8, "Morocco": 24.7, "Philippines": 26.9, "Kenya": 23.2,
       "Tunisia": 26.5, "Ghana": 30.7, "Nigeria": 33.7, "Angola": 38.5,
       "Bolivia": 36.5, "Vietnam": 28.3}
# ND-GAIN Country Index, vulnerability score (0-1, higher = more vulnerable), data
# year 2023, from the ND-GAIN ranking (gain-new.crc.nd.edu/ranking/vulnerability),
# transcribed 2026-12-08.
NDGAIN = {"Pakistan": 0.515, "Egypt": 0.411, "Sri Lanka": 0.475, "Bangladesh": 0.568,
          "Nepal": 0.490, "Jordan": 0.366, "Ethiopia": 0.522, "Zambia": 0.485,
          "India": 0.485, "Morocco": 0.368, "Philippines": 0.444, "Kenya": 0.500,
          "Tunisia": 0.379, "Ghana": 0.448, "Nigeria": 0.481, "Angola": 0.506,
          "Bolivia": 0.451, "Vietnam": 0.468}

# --------------------------------------------------------------------------- #
#  1d. Realised H2-2026 outcomes for the partial back-test                    #
# --------------------------------------------------------------------------- #
# PRE-REGISTERED VALIDATION (not yet run). The realised-outcome test is specified
# in the manuscript (Section 6.8) and runs ONLY when real
# H2-2026 outcomes are supplied at data/realised_h2.csv with columns
#   country, res_loss, infl_h2, pre_reserves
#   res_loss : realised fall in reserve cover, months, Jun->Dec 2026 (higher=worse)
#   infl_h2  : realised H2-2026 cumulative food/fuel CPI change, percentage points
# A blank template is at data/realised_h2_template.csv. No outcome values are
# embedded in this script.
REALISED_CSV = os.path.join(DATA_DIR, "realised_h2.csv")
# Core named in the OSF registration (osf.io/u49qp; text in preregistration/), computed
# with the earlier anchors. The registration update commits to reporting the test for
# BOTH this registered core and the core computed from the current public anchors.
REGISTERED_CORE = ("Ethiopia", "Pakistan", "Zambia")


def load_realised_h2(path=REALISED_CSV):
    """Return {country: (res_loss, infl_h2, pre_reserves)} from a real-data CSV, or
    None if the file is absent or incomplete (the test is then reported as pending)."""
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    need = {"country", "res_loss", "infl_h2", "pre_reserves"}
    if not need.issubset(df.columns):
        return None
    df = df.dropna(subset=list(need))
    if set(df["country"]) != set(COUNTRIES):
        return None
    return {r.country: (float(r.res_loss), float(r.infl_h2), float(r.pre_reserves))
            for r in df.itertuples()}

# --------------------------------------------------------------------------- #
#  1e. IMF quotas (SDR mn) for the auditable costing table                    #
# --------------------------------------------------------------------------- #
# IMF member quotas (SDR millions) for the financing-core economies, used to size
# rapid-access ceilings (RFI/RCF cumulative up to ~100% of quota; RST access up to
# 150% of quota, capped). SDR->USD at approx 1 SDR = US$1.33 (2026 vintage).
# Quotas in force during the shock (IMF country pages; the 16th General Review
# increase had not taken effect at the t2 cut-off). Zambia is kept for comparison.
IMF_QUOTA_SDRMN = {"Pakistan": 2031.0, "Ethiopia": 300.7, "Sri Lanka": 578.8,
                   "Vietnam": 1153.1, "Zambia": 978.2}
SDR_USD = 1.33


def _ahp_matrix() -> np.ndarray:
    tier = {0: "P", 1: "S", 2: "S", 3: "T", 4: "P", 5: "S", 6: "T"}
    val = {("P", "P"): 1, ("S", "S"): 1, ("T", "T"): 1,
           ("P", "S"): 2, ("S", "P"): 0.5,
           ("P", "T"): 3, ("T", "P"): 1 / 3,
           ("S", "T"): 2, ("T", "S"): 0.5}
    A = np.ones((7, 7))
    for i in range(7):
        for j in range(7):
            A[i, j] = val[(tier[i], tier[j])]
    return A


# --------------------------------------------------------------------------- #
#  2. Weighting schemes                                                       #
# --------------------------------------------------------------------------- #
def equal_weights(n: int = 7) -> np.ndarray:
    return np.full(n, 1.0 / n)


def entropy_weights(R: np.ndarray) -> np.ndarray:
    m = R.shape[0]
    col = R.sum(axis=0)
    col[col == 0] = 1e-12
    P = R / col
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(P > 0, P * np.log(P), 0.0)
    E = -(1.0 / np.log(m)) * plogp.sum(axis=0)
    d = 1.0 - E
    return d / d.sum()


def ahp_weights(A: np.ndarray):
    vals, vecs = np.linalg.eig(A)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = vals[k].real
    n = A.shape[0]
    CI = (lam - n) / (n - 1)
    RI = 1.32
    return w, dict(lambda_max=lam, CI=CI, CR=CI / RI)


# --------------------------------------------------------------------------- #
#  3. Scoring, ranking, TOPSIS                                                #
# --------------------------------------------------------------------------- #
def stage_scores(R: np.ndarray, w: np.ndarray, active_mask=None) -> np.ndarray:
    if active_mask is None:
        active_mask = np.ones(R.shape[1], dtype=bool)
    wa = w[active_mask].copy()
    wa = wa / wa.sum()
    # rounded so that mathematically tied scores tie exactly on every platform
    # (otherwise floating-point noise decides tied ranks and Spearman values)
    return np.round(R[:, active_mask] @ wa, 10)


def topsis(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    norm = R / np.sqrt((R ** 2).sum(axis=0, keepdims=True) + 1e-12)
    V = norm * w
    ib, iw = V.max(axis=0), V.min(axis=0)
    d_best = np.sqrt(((V - ib) ** 2).sum(axis=1))
    d_worst = np.sqrt(((V - iw) ** 2).sum(axis=1))
    return d_worst / (d_best + d_worst + 1e-12)


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Competition ('min') ranks: tied scores share the best rank (e.g. 1,2,2,4).
    Scores are rounded first so exact ties are detected on every platform."""
    return rankdata(-np.round(np.asarray(scores, dtype=float), 10), method="min").astype(int)


# --------------------------------------------------------------------------- #
#  4. Set operations                                                          #
# --------------------------------------------------------------------------- #
def high_risk_set(R, j, level=1.0):
    return {COUNTRIES[i] for i in range(R.shape[0]) if R[i, j] >= level}


def complement(s):
    return set(COUNTRIES) - s


def priority_set(oil_thr, fx_cutoff):
    in_e1 = {c for c in COUNTRIES if OIL_DEP[c] > oil_thr}
    in_e5 = {c for c in COUNTRIES if RESERVES[c] < fx_cutoff}
    return in_e1 & in_e5


# --------------------------------------------------------------------------- #
#  5. Scarring (persistence-weighted exposure)                               #
# --------------------------------------------------------------------------- #
def scarring_scores(R, w, rho_vec=None):
    """Sc_i = sum_j w_j rho_j v2_ij / sum_j w_j v2_ij : the persistence-weighted
    SHARE of a country's blockade-stage exposure (1 = all scars, 0 = all eases).
    This is a compositional measure; the denominator (weighted exposure LEVEL) is
    returned alongside so the two can be read together (scarring x level)."""
    rho = np.array([PERSIST[c] for c in CHANNELS]) if rho_vec is None else np.asarray(rho_vec)
    num = R @ (w * rho)
    den = R @ w
    level = den.copy()
    den = np.where(den <= 0, np.nan, den)
    return num / den, level


def scarring_sensitivity(R, w, B=2000, seed=SEED):
    """rho-sensitivity: perturb each persistence parameter rho_j by a uniform
    +/-0.2 (clipped to [0,1]) and record, for each country, the distribution of its
    scarring RANK. Mirrors the weight/threshold bootstraps so the new scarring
    contribution is not resting on hand-set constants. Returns a per-country table
    (median rank, [5,95]) and the distribution of Spearman rho between each perturbed
    ranking and the baseline ranking."""
    rng = np.random.default_rng(seed)
    rho0 = np.array([PERSIST[c] for c in CHANNELS])
    base, _ = scarring_scores(R, w, rho0)
    base_rank = ranks_from_scores(base)
    rank_draws = np.zeros((B, len(COUNTRIES)), dtype=int)
    spear = np.zeros(B)
    for b in range(B):
        rho_b = np.clip(rho0 + rng.uniform(-0.2, 0.2, size=len(rho0)), 0.0, 1.0)
        sc_b, _ = scarring_scores(R, w, rho_b)
        rank_draws[b] = ranks_from_scores(sc_b)
        spear[b] = spearmanr(sc_b, base).correlation
    med = np.median(rank_draws, axis=0).astype(int)
    lo = np.percentile(rank_draws, 5, axis=0).astype(int)
    hi = np.percentile(rank_draws, 95, axis=0).astype(int)
    tbl = pd.DataFrame({"country": COUNTRIES, "baseline_rank": base_rank,
                        "median_rank": med, "p05": lo, "p95": hi}
                       ).sort_values("baseline_rank").reset_index(drop=True)
    diag = dict(spearman_median=float(np.median(spear)),
                spearman_p05=float(np.percentile(spear, 5)),
                spearman_min=float(spear.min()))
    return tbl, diag


# --------------------------------------------------------------------------- #
#  6a. Bootstraps                                                             #
# --------------------------------------------------------------------------- #
def bootstrap(R, w_ahp, w_eq, w_ent, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    rank_draws = np.zeros((B, len(COUNTRIES)), dtype=int)
    member_count = {c: 0 for c in COUNTRIES}
    exact_core = 0
    core_ref = frozenset(sorted(priority_set(OIL_THR, FX_CUTOFF)))

    for b in range(B):
        mix = rng.dirichlet([1.0, 1.0, 1.0])
        wp = mix[0] * w_eq + mix[1] * w_ent + mix[2] * w_ahp
        Rp = R.copy()
        half = (R == 0.5)
        flip = half & (rng.random(R.shape) < 0.10)
        Rp[flip] = Rp[flip] + rng.choice([-0.5, 0.5], size=flip.sum())
        Rp = np.clip(Rp, 0.0, 1.0)
        rank_draws[b] = ranks_from_scores(stage_scores(Rp, wp))

        oil_thr = rng.uniform(0.61, 0.71)
        fx_cut = rng.uniform(2.0, 4.0)
        res_jit = {c: RESERVES[c] + rng.normal(0, 0.25) for c in COUNTRIES}
        in_e1 = {c for c in COUNTRIES if OIL_DEP[c] > oil_thr}
        in_e5 = {c for c in COUNTRIES if res_jit[c] < fx_cut}
        core = in_e1 & in_e5
        for c in core:
            member_count[c] += 1
        if frozenset(sorted(core)) == core_ref:
            exact_core += 1

    med = np.median(rank_draws, axis=0)
    lo = np.percentile(rank_draws, 5, axis=0)
    hi = np.percentile(rank_draws, 95, axis=0)
    rank_tbl = pd.DataFrame({"country": COUNTRIES, "median_rank": med.astype(int),
                             "p05": lo.astype(int), "p95": hi.astype(int)}
                            ).sort_values("median_rank", kind="mergesort").reset_index(drop=True)
    set_tbl = pd.DataFrame({"country": COUNTRIES,
                            "membership_freq": [member_count[c] / B for c in COUNTRIES]}
                           ).sort_values("membership_freq", ascending=False).reset_index(drop=True)
    return rank_tbl, set_tbl, exact_core / B


# --------------------------------------------------------------------------- #
#  6b. Activation-schedule sensitivity                                        #
# --------------------------------------------------------------------------- #
def schedule_sensitivity(R, w_ahp):
    """Recompute the t2 priority core and the AHP top-5 under alternative
    activation schedules. The weight-free core depends only on e1,e5 being active
    at t2, so it is invariant; the ranking margin may move."""
    schedules = {
        "baseline (t2 all on)": [1, 1, 1, 1, 1, 1, 1],
        "remittance off at t2": [1, 1, 0, 1, 1, 1, 1],
        "food/gas off at t2":   [1, 1, 1, 0, 1, 1, 0],
        "only e1,e5 active":    [1, 0, 0, 0, 1, 0, 0],
    }
    core = sorted(priority_set(OIL_THR, FX_CUTOFF))
    rows = []
    for name, mask in schedules.items():
        m = np.array(mask, dtype=bool)
        sc = stage_scores(R, w_ahp, m)
        order = [COUNTRIES[i] for i in np.argsort(-sc, kind="mergesort")][:5]
        rows.append({"schedule": name,
                     "priority_core": ";".join(core),
                     "ahp_top5": ";".join(SHORT[c] for c in order)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  6c. Partial back-test (concordance with realised sovereign distress)       #
# --------------------------------------------------------------------------- #
def backtest(core):
    """Concordance of the financing-priority core with realised sovereign-distress
    status. Precision = share of core members in deep distress; the 'misses' are
    deep-distress economies the tool deliberately routes elsewhere (oil-resilient
    -> debt restructuring) and are reported, not hidden."""
    deep = {c for c in COUNTRIES if DISTRESS[c] == "deep"}
    core = set(core)
    tp = core & deep
    precision = len(tp) / len(core) if core else float("nan")
    recall = len(tp) / len(deep) if deep else float("nan")
    routed_elsewhere = sorted(deep - core)
    rows = [{"country": c, "in_core": c in core, "distress": DISTRESS[c],
             "oil_in_Fe1": OIL_DEP[c] > OIL_THR, "reserves_months": RESERVES[c]}
            for c in COUNTRIES]
    return pd.DataFrame(rows), dict(precision=precision, recall=recall,
                                    deep_distress=sorted(deep),
                                    core=sorted(core),
                                    deep_routed_elsewhere=routed_elsewhere)


# --------------------------------------------------------------------------- #
#  6e. External-index benchmarking                                            #
# --------------------------------------------------------------------------- #
def external_benchmarking(sc_ahp):
    """Benchmark the AHP dashboard ranking and the routing against three
    established structural-vulnerability indices (INFORM, EVI, ND-GAIN). Reports
    Spearman correlations (rank agreement) and, more importantly, the routing
    disagreements the composite indices cannot express."""
    dash = {c: sc_ahp[i] for i, c in enumerate(COUNTRIES)}
    dash_rank = {c: r for c, r in zip(COUNTRIES, ranks_from_scores(np.array([dash[c] for c in COUNTRIES])))}
    idx = {"INFORM": INFORM, "EVI": EVI, "NDGAIN": NDGAIN}
    rows = []
    corr = {}
    for name, d in idx.items():
        vals = np.array([d[c] for c in COUNTRIES])
        r = ranks_from_scores(vals)
        rho = spearmanr([dash[c] for c in COUNTRIES], vals).correlation
        corr[name] = round(float(rho), 3)
        for c, rk in zip(COUNTRIES, r):
            rows.append({"country": c, "index": name, "index_rank": int(rk)})
    idx_rank = {name: {c: rk for c, rk in zip(COUNTRIES,
                       ranks_from_scores(np.array([d[c] for c in COUNTRIES])))}
                for name, d in idx.items()}
    core = sorted(priority_set(OIL_THR, FX_CUTOFF))
    tbl = pd.DataFrame({"country": COUNTRIES,
                        "dashboard_rank": [dash_rank[c] for c in COUNTRIES],
                        "INFORM_rank": [idx_rank["INFORM"][c] for c in COUNTRIES],
                        "EVI_rank": [idx_rank["EVI"][c] for c in COUNTRIES],
                        "NDGAIN_rank": [idx_rank["NDGAIN"][c] for c in COUNTRIES]}
                       ).sort_values("dashboard_rank").reset_index(drop=True)
    # routing disagreements: core members that the indices would NOT prioritise,
    # and index-top economies the framework routes OUT of financing.
    K = len(core)
    disagreements = {}
    for name in idx:
        top_by_index = set(sorted(COUNTRIES, key=lambda c: idx_rank[name][c])[:K])
        disagreements[name] = {
            "index_topK": sorted(top_by_index),
            "core_missed_by_index": sorted(set(core) - top_by_index),
            "index_top_not_in_core": sorted(top_by_index - set(core)),
        }
    return tbl, dict(spearman=corr, core=core, disagreements=disagreements)


# --------------------------------------------------------------------------- #
#  6f. Sample-composition sensitivity                                         #
# --------------------------------------------------------------------------- #
# Plausible additional net-importer economies for the add-in test. e1,e5 anchors
# only (the sole determinants of F(e1)∩F(e5)); values follow the same public
# sources and thresholds as the main sample.
ADDIN_POOL = {
    "Lebanon":     dict(oil=0.98, res=1.2),   # oil-import dependent, reserve-thin
    "Malawi":      dict(oil=1.00, res=1.4),   # oil-import dependent, reserve-thin
    "Mozambique":  dict(oil=0.90, res=2.6),   # oil-import dependent, reserve-thin
    "Cambodia":    dict(oil=0.95, res=6.5),   # oil-import dependent, reserve-rich
    "Senegal":     dict(oil=0.92, res=3.4),   # oil-import dependent, mid reserves
    "Uganda":      dict(oil=0.97, res=4.1),   # oil-import dependent, mid reserves
    "Ecuador":     dict(oil=0.20, res=2.1),   # oil producer, reserve-thin (oil-resilient)
    "Gabon":       dict(oil=0.10, res=2.8),   # oil producer, reserve-thin (oil-resilient)
}


def sample_composition_sensitivity(seed=SEED):
    """Two tests of how the baseline core F(e1) cap F(e5) depends on the panel.
    (a) Leave-k-out: for k=1,2,3 remove every k-subset of the 18 economies, recompute
        F(e1)∩F(e5) on the remainder, and record how often each baseline core member
        survives (it always does unless it is the one removed) and whether any NEW
        economy enters. Because membership is a per-country property, the informative
        statistic is the survival rate of each core member conditional on being present.
    (b) Add-in: append each plausible additional importer (and all pairs) and record
        whether the core is preserved and who else joins."""
    base_core = set(priority_set(OIL_THR, FX_CUTOFF))
    # (a) leave-k-out
    from itertools import combinations
    rows_lko = []
    for k in (1, 2, 3):
        present_count = {c: 0 for c in base_core}
        survive_count = {c: 0 for c in base_core}
        n_subsets = 0
        for drop in combinations(range(len(COUNTRIES)), k):
            n_subsets += 1
            keep = [COUNTRIES[i] for i in range(len(COUNTRIES)) if i not in drop]
            in_e1 = {c for c in keep if OIL_DEP[c] > OIL_THR}
            in_e5 = {c for c in keep if RESERVES[c] < FX_CUTOFF}
            core_k = in_e1 & in_e5
            for c in base_core:
                if c in keep:
                    present_count[c] += 1
                    if c in core_k:
                        survive_count[c] += 1
        for c in sorted(base_core):
            rows_lko.append({"k": k, "member": c,
                             "survival_rate_given_present":
                                 round(survive_count[c] / present_count[c], 3)})
    lko = pd.DataFrame(rows_lko)

    # (b) add-in test
    rows_add = []
    pool = list(ADDIN_POOL.items())
    # singles
    for name, d in pool:
        oil = dict(OIL_DEP); res = dict(RESERVES)
        oil[name] = d["oil"]; res[name] = d["res"]
        in_e1 = {c for c in list(COUNTRIES) + [name] if oil[c] > OIL_THR}
        in_e5 = {c for c in list(COUNTRIES) + [name] if res[c] < FX_CUTOFF}
        core_a = in_e1 & in_e5
        rows_add.append({"added": name, "core_preserved": base_core <= core_a,
                         "new_entrants": ";".join(sorted(core_a - base_core)) or "-",
                         "core_size": len(core_a)})
    # all pairs
    pair_preserved = 0
    n_pairs = 0
    for (n1, d1), (n2, d2) in combinations(pool, 2):
        n_pairs += 1
        oil = dict(OIL_DEP); res = dict(RESERVES)
        oil[n1] = d1["oil"]; res[n1] = d1["res"]
        oil[n2] = d2["oil"]; res[n2] = d2["res"]
        allc = list(COUNTRIES) + [n1, n2]
        in_e1 = {c for c in allc if oil[c] > OIL_THR}
        in_e5 = {c for c in allc if res[c] < FX_CUTOFF}
        core_a = in_e1 & in_e5
        if base_core <= core_a:
            pair_preserved += 1
    add = pd.DataFrame(rows_add)
    diag = dict(base_core=sorted(base_core),
                leave_k_out_min_survival=float(lko["survival_rate_given_present"].min()),
                addin_singles_all_preserve=bool(add["core_preserved"].all()),
                addin_pairs_preserved=f"{pair_preserved}/{n_pairs}")
    return lko, add, diag


# --------------------------------------------------------------------------- #
#  6g. e7 (gas/LNG) informativeness test                                      #
# --------------------------------------------------------------------------- #
def e7_informativeness(R, w_ahp):
    """Is the gas/LNG channel e7 doing work, or is it near-inert in this sample?
    Three diagnostics: (i) how many high-risk (=1.0) flags e7 raises; (ii) whether
    dropping e7 changes any weight-free set-operation result that uses it; (iii) the
    Spearman correlation of the AHP ranking with and without e7 in the active set."""
    j7 = CHANNELS.index("e7")
    n_high = int((R[:, j7] >= 1.0).sum())
    n_elev = int((R[:, j7] == 0.5).sum())
    fe7 = high_risk_set(R, j7, 1.0)
    # set ops that reference e7 in the manuscript menu
    sets = {ch: high_risk_set(R, CHANNELS.index(ch), 1.0) for ch in CHANNELS}
    with_e7 = {"F(e1)capF(e7)": sorted(sets["e1"] & sets["e7"]),
               "F(e4)capF(e7)": sorted(sets["e4"] & sets["e7"])}
    # ranking with vs without e7
    mask_all = np.ones(R.shape[1], dtype=bool)
    mask_no7 = mask_all.copy(); mask_no7[j7] = False
    r_all = stage_scores(R, w_ahp, mask_all)
    r_no7 = stage_scores(R, w_ahp, mask_no7)
    rho = spearmanr(r_all, r_no7).correlation
    core_all = sorted(priority_set(OIL_THR, FX_CUTOFF))  # core doesn't use e7
    diag = dict(e7_high_flags=n_high, e7_elevated_flags=n_elev,
                Fe7=sorted(fe7),
                spearman_rank_with_vs_without_e7=round(float(rho), 3),
                core_uses_e7=False, core=core_all,
                verdict=("informative: raises the sole all-imported-energy flag {Jordan} "
                         "but is otherwise sparse; it does not enter the financing core"))
    return diag, with_e7


# --------------------------------------------------------------------------- #
#  6g2. e6-only perturbation of the transfer-routing group                    #
# --------------------------------------------------------------------------- #
def e6_transfer_sensitivity(R, seed=SEED, B=2000):
    """Isolate how much the TRANSFER-routing group depends on the coarse inflation
    band e6 specifically, holding all other channels fixed. The transfer group is
    F(e1) cap F(e6) (oil-import-dependent AND high embedded inflation); the FINANCING
    core is F(e1) cap F(e5) and does NOT use e6, so it is the control that must stay
    fixed under any e6 perturbation. We flip e6 band-boundary cells (0.5<->1.0 and
    0.5<->0.0) with probability p per 0.5 cell over B seeded draws, recompute both
    sets, and report (i) the baseline transfer group, (ii) how often each baseline
    transfer member survives, (iii) the churn (mean Jaccard vs baseline) of the
    transfer group, and (iv) confirmation that the financing core is invariant."""
    rng = np.random.default_rng(seed + 61)
    j1, j5, j6 = CHANNELS.index("e1"), CHANNELS.index("e5"), CHANNELS.index("e6")
    fe1 = high_risk_set(R, j1, 1.0)
    fe6_base = high_risk_set(R, j6, 1.0)
    transfer_base = fe1 & fe6_base
    core_base = priority_set(OIL_THR, FX_CUTOFF)  # uses e1,e5 only

    def _jaccard(a, b):
        a, b = set(a), set(b)
        u = a | b
        return len(a & b) / len(u) if u else 1.0

    surv = {c: 0 for c in transfer_base}
    jac_sum = 0.0
    core_changed = 0
    p_flip = 0.5   # aggressive: each 0.5 e6 cell re-coded w.p. 0.5; each 1.0 cell softened w.p. 0.25
    for _ in range(B):
        col = R[:, j6].copy()
        for i in range(len(col)):
            if col[i] == 0.5 and rng.random() < p_flip:
                col[i] = 1.0 if rng.random() < 0.5 else 0.0
            elif col[i] == 1.0 and rng.random() < p_flip * 0.5:
                col[i] = 0.5   # allow a high cell to soften occasionally
        fe6 = {COUNTRIES[i] for i in range(len(col)) if col[i] >= 1.0}
        transfer = fe1 & fe6
        for c in transfer_base:
            if c in transfer:
                surv[c] += 1
        jac_sum += _jaccard(transfer, transfer_base)
        # financing core is independent of e6 -> must be invariant
        if priority_set(OIL_THR, FX_CUTOFF) != core_base:
            core_changed += 1

    diag = dict(
        transfer_group_base=sorted(transfer_base),
        financing_core_base=sorted(core_base),
        transfer_member_survival={c: round(surv[c] / B, 3) for c in sorted(transfer_base)},
        transfer_mean_jaccard_vs_base=round(jac_sum / B, 3),
        financing_core_changed_frac=round(core_changed / B, 3),
        note=("e6-only perturbation: the transfer group churns while the financing "
              "core (which does not use e6) is invariant, quantifying the two-tier "
              "confidence structure"))
    return diag


# --------------------------------------------------------------------------- #
#  6h. Pre-registered realised-outcome regression                      #
# --------------------------------------------------------------------------- #
def realised_backtest_regression(sc_ahp, core, scar, realised, seed=SEED):
    """Pre-registered realised-outcome test with four OLS (HC1) specifications and
    permutation inference appropriate to n=18.

    Addresses the definitional-overlap concern directly:
      * model 1  res_loss ~ core + pre_reserves         (core coef with the control)
      * model 1b res_loss ~ core                          (core coef WITHOUT the shared
                 reserve control; if the coefficient survives, it is not merely the
                 pre-shock reserve variable re-entering through the outcome)
      * model 2  infl_h2 ~ core                           (CLEANER test: realised H2
                 inflation is NOT part of the core definition, so a core-vs-non-core
                 inflation gap cannot be definitional)
      * model 3  infl_h2 ~ scarring + pre_reserves        (continuous scarring signal)
    For every reported coefficient we also compute a two-sided PERMUTATION p-value
    (B label reshuffles of the core/scarring regressor), which does not rely on the
    normal approximation and is the honest statistic at n=18.

    Runs only on real outcomes supplied via data/realised_h2.csv; nothing is
    embedded in the script."""
    rng = np.random.default_rng(seed)
    core = set(core)
    scar_map = {c: scar[i] for i, c in enumerate(COUNTRIES)}
    rows = []
    for c in COUNTRIES:
        res_loss, infl, pre = realised[c]
        rows.append(dict(country=c, res_loss=res_loss, infl_h2=infl,
                         in_core=1.0 if c in core else 0.0,
                         scarring=scar_map[c], pre_reserves=pre))
    df = pd.DataFrame(rows)

    def _ols_hc1(y, X, names):
        n, k = X.shape
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ X.T @ y
        resid = y - X @ beta
        S = (X * resid[:, None])
        cov = XtX_inv @ (S.T @ S) @ XtX_inv * (n / (n - k))
        se = np.sqrt(np.diag(cov))
        lo = beta - 1.645 * se
        hi = beta + 1.645 * se
        ss_res = float((resid ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return (pd.DataFrame({"term": names, "coef": beta, "se_hc1": se,
                              "ci90_lo": lo, "ci90_hi": hi}), r2)

    def _perm_p(y, X, focal_col, B=10000):
        """Two-sided permutation p-value for the focal regressor's OLS coefficient,
        reshuffling only the focal column's labels and holding other covariates fixed."""
        def _coef(Xm):
            b = np.linalg.lstsq(Xm, y, rcond=None)[0]
            return b[focal_col]
        obs = _coef(X)
        Xp = X.copy()
        cnt = 0
        col = X[:, focal_col].copy()
        for _ in range(B):
            Xp[:, focal_col] = rng.permutation(col)
            if abs(_coef(Xp)) >= abs(obs) - 1e-12:
                cnt += 1
        return (cnt + 1) / (B + 1)

    out = {}
    y_res = df["res_loss"].to_numpy()
    y_inf = df["infl_h2"].to_numpy()
    core_v = df["in_core"].to_numpy()
    scar_v = df["scarring"].to_numpy()
    pre_v = df["pre_reserves"].to_numpy()
    ones = np.ones(len(df))

    # model 1: res_loss ~ core + pre_reserves
    X1 = np.column_stack([ones, core_v, pre_v])
    t1, r2_1 = _ols_hc1(y_res, X1, ["const", "in_core", "pre_reserves"])
    p1 = _perm_p(y_res, X1.copy(), 1)
    out["res_loss_ctrl"] = (t1, r2_1, p1)

    # model 1b: res_loss ~ core  (NO reserve control)
    X1b = np.column_stack([ones, core_v])
    t1b, r2_1b = _ols_hc1(y_res, X1b, ["const", "in_core"])
    p1b = _perm_p(y_res, X1b.copy(), 1)
    out["res_loss_noctrl"] = (t1b, r2_1b, p1b)

    # model 2: infl_h2 ~ core  (cleaner: inflation not in core definition)
    X2 = np.column_stack([ones, core_v])
    t2, r2_2 = _ols_hc1(y_inf, X2, ["const", "in_core"])
    p2 = _perm_p(y_inf, X2.copy(), 1)
    out["infl_core"] = (t2, r2_2, p2)

    # model 3: infl_h2 ~ scarring + pre_reserves (continuous scarring signal)
    X3 = np.column_stack([ones, scar_v, pre_v])
    t3, r2_3 = _ols_hc1(y_inf, X3, ["const", "scarring", "pre_reserves"])
    p3 = _perm_p(y_inf, X3.copy(), 1)
    out["infl_scarring"] = (t3, r2_3, p3)

    def _c(tbl, term, col):
        return float(tbl.loc[tbl.term == term, col].iloc[0])

    diag = dict(
        core_mean_res_loss=round(float(df.loc[df.in_core == 1, "res_loss"].mean()), 3),
        noncore_mean_res_loss=round(float(df.loc[df.in_core == 0, "res_loss"].mean()), 3),
        # with control
        res_loss_core_coef=round(_c(t1, "in_core", "coef"), 3),
        res_loss_core_ci90=[round(_c(t1, "in_core", "ci90_lo"), 3),
                            round(_c(t1, "in_core", "ci90_hi"), 3)],
        res_loss_core_permp=round(p1, 3),
        # without control (definitional-overlap check)
        res_loss_core_coef_noctrl=round(_c(t1b, "in_core", "coef"), 3),
        res_loss_core_permp_noctrl=round(p1b, 3),
        # cleaner inflation-on-core test
        infl_core_coef=round(_c(t2, "in_core", "coef"), 3),
        infl_core_ci90=[round(_c(t2, "in_core", "ci90_lo"), 3),
                        round(_c(t2, "in_core", "ci90_hi"), 3)],
        infl_core_permp=round(p2, 3),
        # scarring signal
        infl_scarring_coef=round(_c(t3, "scarring", "coef"), 3),
        infl_scarring_ci90=[round(_c(t3, "scarring", "ci90_lo"), 3),
                            round(_c(t3, "scarring", "ci90_hi"), 3)],
        infl_scarring_permp=round(p3, 3),
        note="computed on supplied realised H2-2026 data")
    return df, out, diag


# --------------------------------------------------------------------------- #
#  6i. Auditable costing table for the financing core                         #
# --------------------------------------------------------------------------- #
def costing_table():
    """Convert the prose cost estimates into an auditable table for the financing
    core: RFI/RCF rapid access sized at 100% of IMF quota (cumulative ceiling) and
    RST access at the lower of 150% of quota or SDR 1 billion, converted to USD. Lead times are the institutional
    norms cited in the manuscript."""
    rows = []
    tot_rapid = 0.0
    for c in sorted(priority_set(OIL_THR, FX_CUTOFF)):
        q_sdr = IMF_QUOTA_SDRMN[c]
        rapid_usd = q_sdr * 1.00 * SDR_USD / 1000.0   # US$ bn, 100% of quota
        # RSF/RST access: lower of 150% of quota or SDR 1 billion (IMF RSF factsheet)
        rst_sdr = min(1.50 * q_sdr, 1000.0)
        rst_usd = rst_sdr * SDR_USD / 1000.0          # US$ bn, capped
        tot_rapid += rapid_usd
        rows.append({"economy": c, "quota_SDRmn": q_sdr,
                     "rapid_access_100pct_quota_USDbn": round(rapid_usd, 2),
                     "RST_capped_USDbn": round(rst_usd, 2),
                     "lead_time": "2-6 weeks (RFI/RCF, pre-positioned)"})
    df = pd.DataFrame(rows)
    diag = dict(core_total_rapid_access_USDbn=round(tot_rapid, 2),
                core_total_RST_capped_USDbn=round(float(df["RST_capped_USDbn"].sum()), 2))
    return df, diag


# --------------------------------------------------------------------------- #
#  7. Optional / deferred transmission regression (real-data only)            #
# --------------------------------------------------------------------------- #
def run_regression(panel_csv):
    """The reduced-form pass-through is SIDELINED in the manuscript: the identified
    local-projection successor is deferred to the full-year panel and no point
    estimates are reported. This estimator runs only if a realised monthly panel is
    supplied; otherwise it documents the deferral. No inflation values are fabricated."""
    if not os.path.exists(panel_csv):
        return ("Transmission regression: DEFERRED (sidelined in the manuscript).\n"
                "The manuscript reports only a qualitative transmission statement and\n"
                "specifies an identified local-projection (Jorda) successor for the\n"
                "full-year 2026 panel. No oil->CPI point estimates are claimed.\n\n"
                "This optional estimator runs only if a realised monthly panel is\n"
                "supplied at data/cpi_panel.csv (schema in data/cpi_panel_template.csv).\n"
                "No inflation values are fabricated.\n")
    df = pd.read_csv(panel_csv)
    if "dpi" not in df.columns or df["dpi"].isna().all():
        return ("Transmission regression: panel present but 'dpi' empty; estimation skipped.\n")
    # (local-projection estimator omitted here; populate panel and extend as needed)
    return (f"Panel supplied with {df['dpi'].notna().sum()} inflation observations; "
            "extend run_regression() with the local-projection design to estimate.\n")


# --------------------------------------------------------------------------- #
#  8. Figures                                                                 #
# --------------------------------------------------------------------------- #
def _box(ax, xy, w, h, text, fc, ec, fs=10, tc="black", lw=1.2):
    ax.add_patch(FancyBboxPatch((xy[0]-w/2, xy[1]-h/2), w, h,
                 boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, color=tc, zorder=3)


def _arrow(ax, p, q, color="#444444", lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12,
                 lw=lw, color=color, zorder=1, shrinkA=2, shrinkB=2))


def routing_class(c, core, fe5):
    """Colour class for figures."""
    if c in core:
        return "core"
    if c in fe5:          # reserve-thin but oil-resilient (removed by oil filter)
        return "oilresilient"
    if c == "Jordan":
        return "breadth"
    return "other"


CLASS_COL = {"core": DB, "oilresilient": ORANGE, "breadth": RED, "other": GRAY}


def fig_weights(w_ahp, w_eq, w_ent):
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = np.arange(7); bw = 0.26
    ax.bar(x - bw, w_ahp, bw, label="AHP (declared prior)", color=DB)
    ax.bar(x, w_eq, bw, label="Equal (benchmark)", color=GRAY)
    ax.bar(x + bw, w_ent, bw, label="Entropy (cautionary)", color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{l}" for c, l in zip(CHAN_TEX, CHAN_LONG)], fontsize=9.5)
    ax.set_ylabel(r"Channel weight $w_j$", fontsize=10.5); ax.legend(fontsize=9, frameon=False)
    ax.annotate(r"entropy $\approx %.3f$ on $e_1$" % w_ent[0] + "\n(dispersion pathology)",
                xy=(0 + bw, w_ent[0]), xytext=(0.55, 0.30), fontsize=8.6, color=ORANGE,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.95),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.1))
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(0, max(0.38, w_ent.max()*1.45))
    _save(fig, "fig_weights")


def fig_scores(score_df):
    d = score_df.sort_values("ahp", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.5, 4.6)); x = np.arange(len(d)); bw = 0.27
    ax.bar(x - bw, d["equal"], bw, label="Equal", color=GRAY)
    ax.bar(x, d["entropy"], bw, label="Entropy", color=ORANGE)
    ax.bar(x + bw, d["ahp"], bw, label="AHP", color=DB)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in d["country"]], fontsize=8.5)
    ax.set_ylabel(r"Blockade-stage score $V_{t_2}(u_i)$", fontsize=10.5)
    ax.legend(fontsize=9, frameon=False, ncol=3); ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 0.9)
    _save(fig, "fig_scores")


def fig_rankboot(rank_tbl, core, fe5):
    d = rank_tbl.copy(); n = len(d); fig, ax = plt.subplots(figsize=(8.4, 6.2))
    y = np.arange(n)[::-1]
    for k in range(n):
        col = CLASS_COL[routing_class(d["country"][k], core, fe5)]
        ax.plot([d["p05"][k], d["p95"][k]], [y[k], y[k]], color=col, lw=2.0, alpha=0.55, solid_capstyle="round")
        ax.plot(d["median_rank"][k], y[k], "o", color=col, ms=6, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[c] for c in d["country"]], fontsize=9)
    ax.set_xlabel(r"Bootstrap rank ($1=$ most vulnerable); point $=$ median, bar $=[5,95]$ pct", fontsize=9.5)
    ax.set_xticks(range(1, n + 1)); ax.set_xlim(0.5, n + 0.5); ax.invert_xaxis()
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_rankboot")


def fig_setboot(set_tbl, core, fe5):
    d = set_tbl.copy(); n = len(d); y = np.arange(n)[::-1]
    cols = [CLASS_COL[routing_class(c, core, fe5)] for c in d["country"]]
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    ax.barh(y, d["membership_freq"], color=cols, height=0.62)
    for k in range(n):
        ax.text(d["membership_freq"][k] + 0.015, y[k], f"{d['membership_freq'][k]:.2f}", va="center", fontsize=8)
    ax.axvline(0.5, color=GRAY, ls="--", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[c] for c in d["country"]], fontsize=9)
    ax.set_xlabel(r"Membership frequency in $F(e_1)\cap F(e_5)$ ($B=2000$ draws)", fontsize=9.8)
    ax.set_xlim(0, 1.10); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], marker="s", color="w", markerfacecolor=DB, markersize=10, label="priority core"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=ORANGE, markersize=10, label="oil-resilient, reserve-thin"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=GRAY, markersize=10, label="other")],
              fontsize=8.2, frameon=False, loc="lower right")
    _save(fig, "fig_setboot")


def fig_reserves(core, fe5):
    items = sorted(RESERVES.items(), key=lambda kv: kv[1]); n = len(items)
    names = [k for k, _ in items]; vals = [v for _, v in items]
    y = np.arange(n)[::-1]
    cols = [CLASS_COL[routing_class(k, core, fe5)] for k in names]
    fig, ax = plt.subplots(figsize=(8.8, 6.4))
    ax.barh(y, vals, color=cols, height=0.62, alpha=0.9)
    for tau, ls in zip([2.0, 2.5, 3.0, 3.5, 4.0], [":", "--", "-", "--", ":"]):
        ax.axvline(tau, color=DB, ls=ls, lw=1.0, zorder=1)
    sec = ax.secondary_xaxis("top")
    sec.set_xticks([2.0, 2.5, 3.0, 3.5, 4.0])
    sec.set_xticklabels([r"$2.0$", r"$2.5$", r"$3.0$", r"$3.5$", r"$4.0$"], fontsize=7.6, color=DB)
    sec.tick_params(length=2, pad=1, colors=DB); sec.spines["top"].set_visible(False)
    sec.set_xlabel(r"cutoff $\tau$ (months)", fontsize=8.4, color=DB, labelpad=3)
    for i, (k, v) in enumerate(items):
        ax.text(v + 0.10, y[i], f"{v:.1f}", va="center", fontsize=8, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.set_yticks(y); ax.set_yticklabels([SHORT[k] for k in names], fontsize=9)
    ax.set_xlabel(r"FX reserves (months of imports); cutoff $\tau$ for $F(e_5^{<\tau})$", fontsize=9.8)
    ax.set_xlim(0, 14.5); ax.set_ylim(-0.6, n - 0.4); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], marker="s", color="w", markerfacecolor=DB, markersize=10, label="financing core"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=RED, markersize=10, label="breadth / supply-side (Jordan)"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=ORANGE, markersize=10, label="oil-resilient, reserve-thin (oil filter excludes)"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=GRAY, markersize=10, label="reserve-resilient")],
              fontsize=8.0, frameon=True, framealpha=0.95, edgecolor=LGRAY, loc="upper right")
    _save(fig, "fig_reserves")


def _declutter(labels_vals, min_gap):
    """Given a list of (name, y) sorted by y, nudge y-positions apart by at least
    min_gap so text labels do not collide, preserving order. Returns {name: y_lab}."""
    order = sorted(labels_vals, key=lambda kv: kv[1])
    ys = [y for _, y in order]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    return {order[i][0]: ys[i] for i in range(len(order))}


def fig_slope(t2, t3, core, fe5):
    # Grayscale-safe: distinct marker shapes AND line styles per class, plus colour.
    MARK = {"core": "o", "breadth": "s", "oilresilient": "^", "other": "."}
    LSTY = {"core": "-", "breadth": (0, (1, 1)), "oilresilient": (0, (4, 2)), "other": "-"}
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    left_lab = _declutter([(c, t2[c]) for c in COUNTRIES], 0.0165)
    right_lab = _declutter([(c, t3[c]) for c in COUNTRIES], 0.0165)
    for c in COUNTRIES:
        ya, yb = t2[c], t3[c]; cls = routing_class(c, core, fe5)
        col = CLASS_COL[cls]
        lw = 2.4 if cls in ("core", "breadth") else 1.2
        alpha = 0.95 if cls in ("core", "breadth", "oilresilient") else 0.45
        z = 4 if cls in ("core", "breadth") else 2
        ax.plot([0, 1], [ya, yb], color=col, lw=lw, ls=LSTY[cls], alpha=alpha,
                zorder=z, solid_capstyle="round")
        ax.plot(0, ya, MARK[cls], color=col, ms=5.0, zorder=z + 1)
        ax.plot(1, yb, MARK[cls], color=col, ms=5.0, zorder=z + 1)
        # leader line from node to decluttered label position
        ax.plot([-0.10, -0.02], [left_lab[c], ya], color=col, lw=0.5, alpha=0.5, zorder=1)
        ax.plot([1.02, 1.10], [yb, right_lab[c]], color=col, lw=0.5, alpha=0.5, zorder=1)
        ax.text(-0.12, left_lab[c], SHORT[c], ha="right", va="center", color=col, fontsize=7.6)
        ax.text(1.12, right_lab[c], SHORT[c], ha="left", va="center", color=col, fontsize=7.6)
    ax.set_xlim(-0.55, 1.55)
    _lo = min(min(left_lab.values()), min(right_lab.values())) - 0.03
    _hi = max(max(left_lab.values()), max(right_lab.values())) + 0.03
    ax.set_ylim(_lo, _hi)
    ax.set_xticks([0, 1]); ax.set_xticklabels([r"$t_2$ (blockade)", r"$t_3$ (re-routing)"], fontsize=10.5)
    ax.set_ylabel(r"AHP score $V_{t_k}(u_i)$", fontsize=10.5); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], color=DB, lw=2.4, ls="-", marker="o", label="financing core (scars)"),
                       Line2D([0], [0], color=RED, lw=2.4, ls=(0, (1, 1)), marker="s", label="Jordan (breadth, eases)"),
                       Line2D([0], [0], color=ORANGE, lw=1.6, ls=(0, (4, 2)), marker="^", label="oil-resilient, reserve-thin"),
                       Line2D([0], [0], color=GRAY, lw=1.2, ls="-", marker=".", label="other")],
              fontsize=8.2, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    _save(fig, "fig_slope")


def fig_scarring(scar_df, core, fe5):
    d = scar_df.dropna(subset=["scarring"]).sort_values("scarring", ascending=True).reset_index(drop=True)
    n = len(d); y = np.arange(n)
    cols = [CLASS_COL[routing_class(c, core, fe5)] for c in d["country"]]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.barh(y, d["scarring"], color=cols, height=0.62, alpha=0.9)
    for k in range(n):
        ax.text(d["scarring"][k] + 0.01, y[k], f"{d['scarring'][k]:.2f}", va="center", fontsize=8)
    ax.axvline(0.5, color=GRAY, ls="--", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[c] for c in d["country"]], fontsize=9)
    ax.set_xlabel(r"Scarring score $Sc(u_i)=\sum_j w_j\rho_j v_{2,j}/\sum_j w_j v_{2,j}$", fontsize=9.8)
    ax.set_xlim(0, 1.0); ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.51, 0.3, "easing $\\leftarrow$ | $\\rightarrow$ scarring", fontsize=8.5, color=GRAY)
    ax.legend(handles=[Line2D([0], [0], marker="s", color="w", markerfacecolor=DB, markersize=10, label="financing core"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=ORANGE, markersize=10, label="oil-resilient, reserve-thin"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=RED, markersize=10, label="Jordan (breadth)"),
                       Line2D([0], [0], marker="s", color="w", markerfacecolor=GRAY, markersize=10, label="other")],
              fontsize=8.0, frameon=False, loc="lower right")
    _save(fig, "fig_scarring")


def fig_scarringlevel(scar_df, core, fe5):
    """Scatter of scarring SHARE (composition, y) against weighted exposure LEVEL
    (x). Clarifies that a high scarring score need not mean a high exposure level:
    the financing core sits high-right (high level AND high persistence); Bolivia
    sits high-left (high persistence but moderate level); Jordan sits low (eases)."""
    d = scar_df.dropna(subset=["scarring"]).copy()
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for _, r in d.iterrows():
        c = r["country"]
        if c in core:
            col, z, ms = RED, 5, 80
        elif c in fe5:
            col, z, ms = ORANGE, 4, 70
        else:
            col, z, ms = DB, 3, 45
        ax.scatter(r["exposure_level"], r["scarring"], s=ms, color=col, zorder=z,
                   edgecolor="white", linewidth=0.8)
        off, ha = {"Sri Lanka": ((-6, -11), "right")}.get(c, ((5, 3), "left"))
        ax.annotate(SHORT[c], (r["exposure_level"], r["scarring"]), ha=ha,
                    textcoords="offset points", xytext=off, fontsize=7.6, color=col)
    ax.axhline(0.5, color=GRAY, ls="--", lw=0.8)
    ax.set_xlabel(r"Weighted exposure level $\sum_j w_j v_{2,j}$ (severity)", fontsize=10.5)
    ax.set_ylabel(r"Scarring share $\mathrm{Sc}(u_i)$ (composition)", fontsize=10.5)
    ax.text(0.02, 0.97, "high persistence,\nmoderate level",
            transform=ax.transAxes, fontsize=8, color=ORANGE, va="top")
    ax.text(0.97, 0.97, "high level &\nhigh persistence", transform=ax.transAxes,
            fontsize=8, color=RED, va="top", ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, markersize=9, label="financing core"),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE, markersize=9, label=r"reserve-thin, oil-resilient ($F(e_5)\setminus$core)"),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor=DB, markersize=9, label="other")],
              fontsize=8, frameon=False, loc="lower right")
    _save(fig, "fig_scarringlevel")


def fig_brent():
    fig, ax = plt.subplots(figsize=(9.0, 4.4)); x = range(len(BRENT_VALS))
    ax.plot(x, BRENT_VALS, "-o", color=DB, ms=4, lw=1.8)
    ax.plot(BRENT_INTRADAY[0], BRENT_INTRADAY[1], "o", color=RED, ms=7)
    ax.annotate(r"intraday $\$126.41$ (30 Apr)", xy=BRENT_INTRADAY, xytext=(6.0, 128),
                color=RED, fontsize=9, arrowprops=dict(arrowstyle="-|>", color=RED, lw=1))
    ax.annotate(r"pre-war $\sim\$73$", xy=(0, 73), xytext=(0.2, 66), color=DB, fontsize=8.6)
    ax.annotate(r"March peak $\sim\$118$", xy=(3, 118), xytext=(2.4, 123), color=DB, fontsize=8.6)
    ax.annotate(r"eased to $\sim\$80$–$\$95$", xy=(13, 81), xytext=(10.6, 72), color=DB, fontsize=8.6)
    ax.set_xticks(list(x)); ax.set_xticklabels(BRENT_LABELS, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel(r"Brent (US\$/bbl)", fontsize=10.5); ax.set_ylim(60, 133)
    ax.grid(color="#EEEEEE", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig_brent")


# ---- supplementary figures ----------------------------------------------------- #
# --------------------------------------------------------------------------- #
#  Icon helpers (Font Awesome Free solid font, SIL OFL 1.1; icons CC BY 4.0)   #
# --------------------------------------------------------------------------- #
from matplotlib.font_manager import FontProperties
from matplotlib import patheffects as _pe

ICON_FONT = os.path.join(ROOT, "assets", "fonts", "fa-solid-900.ttf")
ICONS = {  # Font Awesome 6 Free (solid) code points
    "globe": "", "diagram": "", "calendar": "", "table": "",
    "hourglass": "", "scale": "", "chart": "", "filter": "",
    "ranking": "", "shield": "", "cash": "", "invoice": "",
    "boxes": "", "oilwell": "", "vault": "", "remit": "",
    "trend": "", "wheat": "", "ship": "", "landmark": "",
    "people": "", "flag": "",
}
INK, MUTED, CARD = "#1F2A37", "#5B6675", "#FFFFFF"
TIER = {"primary": ("#B42318", "#FDECEA"), "secondary": ("#15539E", "#E8F0FA"),
        "tertiary": ("#1B7F6E", "#E6F4F1")}


def _tint(hexcol, f=0.88):
    """Mix a colour with white (f = share of white) for solid, light card fills."""
    h = hexcol.lstrip("#")[:6]
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(c + (255 - c) * f) for c in (r, g, b))


_SANS = {"font.family": "DejaVu Sans", "mathtext.fontset": "cm"}   # LaTeX (Computer Modern) symbols


def _icon_font(size):
    if not os.path.exists(ICON_FONT):
        raise FileNotFoundError(f"icon font missing: {ICON_FONT}")
    return FontProperties(fname=ICON_FONT, size=size)


def _icon(ax, x, y, name, size=13, color="white"):
    ax.text(x, y, ICONS[name], fontproperties=_icon_font(size), color=color,
            ha="center", va="center", zorder=6)


def _badge(ax, x, y, r, name, fc, size=13):
    ax.add_patch(Circle((x + 0.035, y - 0.035), r, fc="#00000014", ec="none", zorder=4))
    ax.add_patch(Circle((x, y), r, fc=fc, ec="white", lw=1.6, zorder=5))
    _icon(ax, x, y, name, size=size)


def _card(ax, x, y, w, h, fc=CARD, ec="#D6DCE4", accent=None, lw=1.0, z=2, accent_top=False):
    """Rounded card with a soft drop shadow and an optional left accent bar."""
    ax.add_patch(FancyBboxPatch((x + 0.06, y - 0.07), w, h,
                 boxstyle="round,pad=0,rounding_size=0.16", fc="#0F172A", ec="none",
                 alpha=0.08, zorder=z - 1))
    body = ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.16",
                        fc=fc, ec=ec, lw=lw, zorder=z))
    if accent:   # accent bar clipped to the card's rounded outline
        bar = ax.add_patch(Rectangle((x, y + h - 0.075) if accent_top else (x, y),
                                     w if accent_top else 0.12, 0.075 if accent_top else h,
                                     fc=accent, ec="none", zorder=z + 0.5))
        bar.set_clip_path(body)


def _flow(ax, p, q, color="#8A94A3", lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color,
                 lw=lw, shrinkA=0, shrinkB=0, zorder=1,
                 connectionstyle="arc3,rad=0"))


def _step_card(ax, x, y, w, h, icon, title, sub, col, tint, title_fs=10.2, sub_fs=8.6):
    _card(ax, x, y, w, h, fc=tint, ec=col + "55", accent=col)
    r = min(0.36, h * 0.34)
    _badge(ax, x + 0.30 + r, y + h / 2, r, icon, col, size=12.5 * r / 0.36)
    tx = x + 0.30 + 2 * r + 0.22
    if sub:
        ax.text(tx, y + h * 0.63, title, fontsize=title_fs, weight="bold", color=INK, va="center", zorder=6)
        ax.text(tx, y + h * 0.31, sub, fontsize=sub_fs, color=MUTED, va="center", zorder=6)
    else:
        ax.text(tx, y + h / 2, title, fontsize=title_fs, weight="bold", color=INK, va="center", zorder=6)


def fig_flowchart():
    """End-to-end pipeline as illustrated step cards (Supplementary Fig. S1)."""
    with plt.rc_context(_SANS):
        _fig_flowchart()


def _fig_flowchart():
    """Five phase bands x three equal cards, drawn at print scale (8.6 in wide, set at
    full text width): icon on top, one-line title, one-line descriptor, all centred.
    Math is set in Computer Modern to match the manuscript."""
    FW = 8.6                                  # figure width (in) ~ printed width
    X0, BAND_L, GX, RM = 0.74, 0.10, 0.14, 0.10
    CW = (FW - X0 - RM - 2 * GX) / 3          # equal card width
    CH, PAD, GAP = 1.12, 0.09, 0.34           # card height, band padding, band gap
    rows = [
        ("INPUTS", "#5B6675", [
            ("globe", r"Universe $U$", "18 import-dependent economies", None),
            ("diagram", r"Channels $E$", r"seven channels $e_1,\ldots,e_7$", None),
            ("calendar", r"Stages $T$", r"$t_0$ pre-war to $t_3$ re-routing", None)]),
        ("SCORING", "#15539E", [
            ("table", "Graded scoring", r"$v_{k,j}(u_i)\in\{0,\,0.5,\,1\}$", None),
            ("hourglass", "Activation & persistence", r"active set $A_t$, persistence $\rho_j$", None),
            ("scale", "Channel weights", r"$w_j$: AHP, equal, entropy", None)]),
        ("DECISION", "#B42318", [
            ("chart", "Stage scores & scarring", r"$V_{t_k}(u_i)$ and $\mathrm{Sc}(u_i)$", "#15539E"),
            ("filter", "Weight-free set operations", r"$F_t(e_1)\cap F_t(e_5)$ and $R_t(e)$", None),
            ("ranking", "Ranking & TOPSIS", "benchmark only, not routing", "#8A94A3")]),
        ("CHECKS", "#C2700A", [
            ("shield", "Bootstrap & sensitivity", r"$B=2000$ draws, cutoffs $\tau$", None),
            ("people", "Sample checks", r"leave-$k$-out and add-in", None),
            ("flag", "External validation", "INFORM, EVI, ND-GAIN, OSF", None)]),
        ("ROUTING", "#1B7F6E", [
            ("cash", "Financing", "rapid IMF liquidity, swap lines", "#2E7D32"),
            ("landmark", "Debt relief", "reserve-thin oil producers", "#7A4BB5"),
            ("boxes", "Supply & transfers", "stocks, LNG, cash transfers", "#1B7F6E")]),
    ]
    n = len(rows); BH = CH + 2 * PAD
    FH = 0.12 + n * BH + (n - 1) * GAP + 0.26
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    fits, centres = [], []
    y = FH - 0.12 - BH
    for lab, pc, cards in rows:
        ax.add_patch(FancyBboxPatch((BAND_L, y), FW - BAND_L - 0.04, BH,
                     boxstyle="round,pad=0,rounding_size=0.12", fc=_tint(pc, 0.95),
                     ec=_tint(pc, 0.72), lw=0.8, zorder=0))
        ax.text(BAND_L + 0.27, y + BH / 2, lab, rotation=90, fontsize=8.0, weight="bold",
                color=pc, ha="center", va="center")
        cy, xs = y + PAD, []
        for k, (ic, title, sub, cc) in enumerate(cards):
            col = cc or pc
            x = X0 + k * (CW + GX); xm = x + CW / 2
            _card(ax, x, cy, CW, CH, fc="white", ec=_tint(col, 0.55), accent=col, accent_top=True)
            if ic == "ranking":
                ax.patches[-2].set_linestyle((0, (4, 3)))
            _badge(ax, xm, cy + CH - 0.36, 0.205, ic, col, size=9.5)
            t1 = ax.text(xm, cy + 0.43, title, fontsize=9.6, weight="bold", color=INK,
                         ha="center", va="center", zorder=6)
            t2 = ax.text(xm, cy + 0.18, sub, fontsize=8.4, color=MUTED, ha="center",
                         va="center", zorder=6)
            fits += [(t1, x + 0.06, x + CW - 0.06), (t2, x + 0.06, x + CW - 0.06)]
            xs.append(xm)
        centres.append((y, xs))
        y -= GAP + BH
    for (ya, xs), (yb, _) in zip(centres[:-1], centres[1:]):
        for xc in xs:
            _flow(ax, (xc, ya + 0.01), (xc, yb + BH - 0.01), color="#8A94A3", lw=1.3)
    ax.text(FW - 0.06, 0.12, "Icons: Font Awesome Free (CC BY 4.0)", fontsize=6.2,
            color="#A0A8B4", ha="right", va="center")
    # layout check: every label must sit inside its card
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    over = []
    for t, xl, xr in fits:
        (x0, _), (x1, _) = inv.transform(t.get_window_extent(rend).get_points())
        if x0 < xl or x1 > xr:
            over.append(t.get_text())
    if over:
        raise RuntimeError("flowchart text overflows its card: " + "; ".join(over))
    _save(fig, "fig_flowchart")


def fig_channels(w_ahp):
    """Channel taxonomy (Supplementary Fig. S2): icon, indicator, source, threshold and AHP
    weight for each channel, grouped by priority tier."""
    with plt.rc_context(_SANS):
        _fig_channels(w_ahp)


def _fig_channels(w_ahp):
    """Channel taxonomy at print scale (8.6 in wide, set at full text width).
    Column 1 stacks channel name, indicator and source; then threshold and weight."""
    w = dict(zip(CHANNELS, w_ahp))
    rows = [
        ("e1", "oilwell", "Oil-import dependence", "Net oil imports / oil consumption",
         "Energy Institute (2024)", r"$>0.66$", "primary"),
        ("e5", "vault", "FX-reserve adequacy", "Reserves in months of imports",
         "World Bank WDI (2024)", r"$<3$ months", "primary"),
        ("e2", "invoice", "External-debt distress", "Default, market access, IMF arrangement",
         "IMF releases; market reports", "deep distress", "secondary"),
        ("e3", "remit", "Gulf remittance exposure", "Remittances/GDP and GCC corridor share",
         "World Bank-KNOMAD", "both high", "secondary"),
        ("e6", "trend", "Inflation pass-through", "Food/fuel CPI weight and pass-through",
         "National CPI; World Bank CMO", r"$\geq 0.40$ and fast", "secondary"),
        ("e4", "wheat", "Food-import reliance", "Cereal-import dependency",
         "FAO / FAOSTAT", "high cereal imports", "tertiary"),
        ("e7", "ship", "Gas / LNG exposure", "LNG-import reliance, Hormuz routing",
         "IEA; EIA", "high LNG reliance", "tertiary"),
    ]
    FW, FH = 8.6, 7.0
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    L, R = 0.08, FW - 0.08
    xs = dict(icon=0.48, name=0.86, thr=5.05, wbar=6.85)
    thr_w, bar_w = 1.55, 1.05
    hy = FH - 0.22
    for k, lab, ha, dx in [("name", "Channel, indicator and source", "left", 0),
                           ("thr", "High-risk threshold", "center", thr_w / 2),
                           ("wbar", "AHP weight", "left", 0)]:
        ax.text(xs[k] + dx, hy, lab.upper(), fontsize=7.2, weight="bold", color="#8A94A3",
                va="center", ha=ha)
    ax.plot([L, R], [hy - 0.17, hy - 0.17], color="#E3E8EF", lw=1.0)
    hgt, gap = 0.74, 0.07
    y = hy - 0.30 - hgt
    wmax = max(w.values()); chk = []
    for code, ic, name, ind, src, thr, tier in rows:
        col, tint = TIER[tier]
        _card(ax, L, y, R - L, hgt, fc="white", ec="#E1E6ED", accent=col)
        _badge(ax, xs["icon"], y + hgt / 2, 0.20, ic, col, size=9.0)
        ax.text(xs["name"], y + hgt * 0.75, rf"$e_{code[1]}$  " + name, fontsize=9.4, weight="bold",
                color=INK, va="center")
        t1 = ax.text(xs["name"], y + hgt * 0.45, ind, fontsize=8.0, color=MUTED, va="center")
        t2 = ax.text(xs["name"], y + hgt * 0.18, "Source: " + src, fontsize=7.6, color="#8A94A3",
                     va="center", style="italic")
        ax.add_patch(FancyBboxPatch((xs["thr"], y + hgt / 2 - 0.15), thr_w, 0.30,
                     boxstyle="round,pad=0,rounding_size=0.15", fc=tint, ec=col + "66", lw=0.8, zorder=3))
        t3 = ax.text(xs["thr"] + thr_w / 2, y + hgt / 2, thr, fontsize=8.0, color=col, ha="center",
                     va="center", weight="bold", zorder=4)
        bw = bar_w * w[code] / wmax
        ax.add_patch(FancyBboxPatch((xs["wbar"], y + hgt / 2 - 0.08), bar_w, 0.16,
                     boxstyle="round,pad=0,rounding_size=0.08", fc="#EEF1F5", ec="none", zorder=3))
        ax.add_patch(FancyBboxPatch((xs["wbar"], y + hgt / 2 - 0.08), bw, 0.16,
                     boxstyle="round,pad=0,rounding_size=0.08", fc=col, ec="none", zorder=4))
        ax.text(xs["wbar"] + bar_w + 0.1, y + hgt / 2, f"{w[code]:.3f}", fontsize=8.2, color=INK, va="center")
        chk += [(t1, xs["name"], xs["thr"] - 0.1), (t2, xs["name"], xs["thr"] - 0.1),
                (t3, xs["thr"] + 0.06, xs["thr"] + thr_w - 0.06)]
        y -= hgt + gap
    ly = y + hgt - 0.22
    ax.text(L + 0.05, ly, "Priority tier", fontsize=8.0, weight="bold", color=INK, va="center")
    for (lab, tier), xx in zip([(r"primary $e_1, e_5$ (financing core)", "primary"),
                                (r"secondary $e_2, e_3, e_6$", "secondary"),
                                (r"tertiary $e_4, e_7$", "tertiary")], [1.0, 3.75, 5.75]):
        col, tint = TIER[tier]
        ax.add_patch(FancyBboxPatch((xx, ly - 0.08), 0.28, 0.16, boxstyle="round,pad=0,rounding_size=0.05",
                     fc=tint, ec=col, lw=1.0))
        ax.text(xx + 0.36, ly, lab, fontsize=7.8, color=col, va="center")
    ax.text(L + 0.05, ly - 0.30, r"4-A mapping: availability ($e_1, e_5, e_7$), affordability ($e_4, e_6$), "
            r"accessibility ($e_2, e_3$).", fontsize=7.2, color="#8A94A3", style="italic", va="center")
    ax.text(R, ly - 0.30, "Icons: Font Awesome Free (CC BY 4.0)", fontsize=6.2, color="#A0A8B4",
            ha="right", va="center")
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    over = []
    for t, xl, xr in chk:
        (x0, _), (x1, _) = inv.transform(t.get_window_extent(rend).get_points())
        if x0 < xl - 0.02 or x1 > xr:
            over.append(t.get_text())
    if over:
        raise RuntimeError("channel figure text overflows its column: " + "; ".join(over))
    _save(fig, "fig_channels")


def fig_stages():
    stages = ["t0", "t1", "t2", "t3"]; titles = [r"$t_0$ pre-war", r"$t_1$ strikes", r"$t_2$ blockade", r"$t_3$ re-routing"]
    M = np.array([STAGE_ACTIVE[s] for s in stages])
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for i in range(4):
        for j in range(7):
            on = M[i, j]
            ax.add_patch(Rectangle((j, 3 - i), 0.92, 0.92, fc=DB if on else "white",
                         ec=DB if on else LGRAY, lw=1.0, alpha=0.85 if on else 1))
            if on:
                ax.text(j + 0.46, 3 - i + 0.46, "on", ha="center", va="center", color="white", fontsize=8.5)
    ax.set_xlim(-0.1, 7.1); ax.set_ylim(-0.1, 4.0)
    ax.set_xticks([j + 0.46 for j in range(7)]); ax.set_xticklabels([f"{c}\n{l}" for c, l in zip(CHAN_TEX, CHAN_LONG)], fontsize=9.5)
    ax.set_yticks([3 - i + 0.46 for i in range(4)]); ax.set_yticklabels(titles, fontsize=10)
    ax.xaxis.set_ticks_position("top")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    _save(fig, "fig_stages")


def fig_graded():
    fig, ax = plt.subplots(figsize=(7.8, 8.2))
    cmap = matplotlib.colors.ListedColormap(["#F2F2F2", "#F4C2A1", "#C0392B"])
    norm = matplotlib.colors.BoundaryNorm([-0.25, 0.25, 0.75, 1.25], cmap.N)
    im = ax.imshow(GRADED_T2, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(7)); ax.set_xticklabels([f"{c}\n{l}" for c, l in zip(CHAN_TEX, CHAN_LONG)], fontsize=9.5)
    ax.set_yticks(range(len(COUNTRIES))); ax.set_yticklabels(COUNTRIES, fontsize=9)
    ax.xaxis.set_ticks_position("top")
    for i in range(len(COUNTRIES)):
        for j in range(7):
            v = GRADED_T2[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v == 1.0 else "black", fontsize=7.6)
    ax.set_xticks(np.arange(-.5, 7, 1), minor=True); ax.set_yticks(np.arange(-.5, len(COUNTRIES), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 0.5, 1.0], fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels([r"$0$", r"$0.5$", r"$1$"], fontsize=8.5)
    _save(fig, "fig_graded")


def fig_euler(core, fe5):
    fig, ax = plt.subplots(figsize=(8.6, 5.4)); ax.set_xlim(-6.4, 6.6); ax.set_ylim(-3.6, 3.8); ax.axis("off"); ax.set_aspect("equal")
    ax.add_patch(Ellipse((-1.2, 0), 9.8, 5.4, fc=DB, ec=DB, alpha=0.06, lw=2))
    ax.text(-5.6, 2.35, r"$F(e_1)$ oil-high", color=DB, fontsize=11)
    ax.add_patch(Ellipse((-2.6, -0.2), 4.0, 2.6, fc=RED, ec=RED, alpha=0.12, lw=2))
    ax.text(-2.6, -1.75, r"$F(e_1)\cap F(e_5)$", color=RED, fontsize=10, ha="center")
    ax.text(-2.6, 0.2, ", ".join(SHORT[c] for c in sorted(core)), ha="center", fontsize=9)
    ax.add_patch(Ellipse((2.7, -0.2), 3.6, 2.6, fc=ORANGE, ec=ORANGE, alpha=0.10, lw=2))
    ax.text(3.4, 1.35, r"$F(e_5)\setminus F(e_1)$", color=ORANGE, fontsize=10)
    oilres = sorted(fe5 - set(core))
    ax.text(2.7, -0.2, ", ".join(SHORT[c] for c in oilres), ha="center", fontsize=9)
    ax.text(2.7, -1.7, "oil-resilient,\nreserve-thin", color=ORANGE, fontsize=8.5, ha="center")
    ax.plot(5.6, 2.3, "o", color="black", ms=4); ax.text(5.6, 2.65, "Jordan\n(breadth)", ha="center", fontsize=8.5)
    _save(fig, "fig_euler")


def fig_scenario(core):
    fig, ax = plt.subplots(figsize=(9.2, 4.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    base = sorted(core)
    def _added(tau):
        return base + sorted(set(priority_set(OIL_THR, tau)) - set(base))
    scen = [("Short blockade", r"$\tau\approx3.0$", base, DB),
            ("Partial re-routing", r"$\tau\approx3.5$", _added(3.5), ORANGE),
            ("Prolonged blockade", r"$\tau\approx4.0$", _added(4.0), RED)]
    xs = [1.7, 5.0, 8.3]
    for (name, tau, members, col), xc in zip(scen, xs):
        ax.text(xc, 5.5, name, ha="center", fontsize=10.5, weight="bold")
        ax.text(xc, 5.05, tau, ha="center", fontsize=9.5, color=col)
        h = 0.5 * len(members) + 0.6
        ax.add_patch(FancyBboxPatch((xc - 1.5, 4.4 - h), 3.0, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                     fc=col, ec=col, alpha=0.12, lw=1.6))
        for i, m in enumerate(members):
            isbase = m in base
            ax.text(xc, 4.05 - i * 0.48, SHORT[m], ha="center", fontsize=9,
                    color="black" if isbase else col, weight="bold" if not isbase else "normal")
    for x0, x1 in [(xs[0] + 1.55, xs[1] - 1.55), (xs[1] + 1.55, xs[2] - 1.55)]:
        _arrow(ax, (x0, 2.6), (x1, 2.6), color=GRAY, lw=1.6)
    ax.text(5.0, 0.4, r"financing queue widens outward from the baseline core as buffers exhaust",
            ha="center", fontsize=9, color=GRAY, style="italic")
    _save(fig, "fig_scenario")


def fig_extbench(ext_tbl, core):
    """Dashboard rank vs three external indices; core members highlighted. Shows
    that the framework's ordering diverges from generic vulnerability indices and,
    crucially, that the indices would prioritise oil-resilient producers the oil
    filter removes. Grayscale-safe via distinct markers."""
    d = ext_tbl.copy()
    order = d.sort_values("dashboard_rank")["country"].tolist()
    ypos = {c: i for i, c in enumerate(order[::-1])}
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    series = [("dashboard_rank", DB, "o", "Framework (AHP)"),
              ("INFORM_rank", TEAL, "s", "INFORM Risk"),
              ("EVI_rank", ORANGE, "^", "EVI"),
              ("NDGAIN_rank", GRAY, "D", "ND-GAIN vuln.")]
    for col, colour, mk, lab in series:
        ax.scatter([d.set_index("country").loc[c, col] for c in order],
                   [ypos[c] for c in order], s=42, marker=mk, color=colour,
                   label=lab, alpha=0.9, zorder=3, edgecolors="white", linewidths=0.5)
    for c in order:
        yy = ypos[c]
        xs = [d.set_index("country").loc[c, col] for col, *_ in series]
        ax.plot([min(xs), max(xs)], [yy, yy], color=LGRAY, lw=0.8, zorder=1)
    for c in core:
        ax.axhspan(ypos[c] - 0.4, ypos[c] + 0.4, color=DB, alpha=0.06, zorder=0)
    ax.set_yticks([ypos[c] for c in order]); ax.set_yticklabels([SHORT[c] for c in order], fontsize=8.5)
    ax.set_xlabel(r"Rank ($1=$ most vulnerable / highest risk)", fontsize=10)
    ax.set_xlim(0.5, 18.5); ax.invert_xaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.4, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    ax.set_title("Framework routing vs. established vulnerability indices",
                 fontsize=10.5, pad=8)
    _save(fig, "fig_extbench")


def fig_backtest(rb_df, core):
    """Pre-registered realised-outcome test: realised reserve loss by core vs
    non-core (left) and realised H2 inflation vs scarring score (right). Clearly a
    provisional, CI-dominated illustration; grayscale-safe markers."""
    core = set(core)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    # left: reserve loss, core vs non-core
    grp_core = rb_df[rb_df.in_core == 1]["res_loss"].to_numpy()
    grp_non = rb_df[rb_df.in_core == 0]["res_loss"].to_numpy()
    a1.scatter(np.full(len(grp_non), 0) + np.random.default_rng(1).normal(0, 0.04, len(grp_non)),
               grp_non, color=GRAY, marker="o", s=36, alpha=0.8, label="non-core")
    a1.scatter(np.full(len(grp_core), 1) + np.random.default_rng(2).normal(0, 0.03, len(grp_core)),
               grp_core, color=DB, marker="s", s=52, alpha=0.9, label="financing core")
    a1.plot([-0.2, 0.2], [grp_non.mean()] * 2, color=GRAY, lw=2.2)
    a1.plot([0.8, 1.2], [grp_core.mean()] * 2, color=DB, lw=2.2)
    a1.set_xticks([0, 1]); a1.set_xticklabels(["non-core", "core"], fontsize=9.5)
    a1.set_ylabel("Realised reserve loss (months, H2-2026)", fontsize=9.5)
    a1.set_title(r"(a) reserve loss by class", fontsize=10)
    a1.spines[["top", "right"]].set_visible(False)
    a1.text(0.5, a1.get_ylim()[1] * 0.98, "provisional", ha="center", va="top",
            fontsize=8, color=RED, style="italic")
    # right: inflation vs scarring
    for _, r in rb_df.iterrows():
        col = DB if r["country"] in core else GRAY
        mk = "s" if r["country"] in core else "o"
        a2.scatter(r["scarring"], r["infl_h2"], color=col, marker=mk, s=44, alpha=0.85, zorder=3)
        a2.text(r["scarring"] + 0.004, r["infl_h2"], SHORT[r["country"]], fontsize=6.8, va="center")
    # OLS fit line
    xs = rb_df["scarring"].to_numpy(); ys = rb_df["infl_h2"].to_numpy()
    b1, b0 = np.polyfit(xs, ys, 1)
    xg = np.linspace(xs.min(), xs.max(), 20)
    a2.plot(xg, b0 + b1 * xg, color=RED, lw=1.6, ls="--", zorder=2)
    a2.set_xlabel(r"Scarring score $\mathrm{Sc}(u_i)$", fontsize=9.5)
    a2.set_ylabel("Realised H2-2026 food/fuel CPI (pp)", fontsize=9.5)
    a2.set_title(r"(b) inflation vs scarring", fontsize=10)
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig_backtest")


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
def main():
    print("DSS-Hormuz reproducibility pipeline (18-country sample)")
    print("-" * 56)

    w_eq = equal_weights()
    w_ent = entropy_weights(GRADED_T2)
    w_ahp, ahp_diag = ahp_weights(_ahp_matrix())
    pd.DataFrame({"channel": CHANNELS, "equal": w_eq, "entropy": w_ent, "ahp": w_ahp}
                 ).to_csv(os.path.join(RES_DIR, "weights.csv"), index=False)
    print(f"AHP: lambda_max={ahp_diag['lambda_max']:.4f}  CI={ahp_diag['CI']:.4f}  CR={ahp_diag['CR']:.4f}")

    sc = pd.DataFrame({"country": COUNTRIES,
                       "equal": stage_scores(GRADED_T2, w_eq),
                       "entropy": stage_scores(GRADED_T2, w_ent),
                       "ahp": stage_scores(GRADED_T2, w_ahp)})
    sc.to_csv(os.path.join(RES_DIR, "scores_t2.csv"), index=False)

    topsis_cc = topsis(GRADED_T2, w_ahp)
    static = stage_scores(GRADED_T2, w_eq)
    bench = pd.DataFrame({"country": COUNTRIES,
                          "dashboard_ahp_rank": ranks_from_scores(sc["ahp"].to_numpy()),
                          "static_rank": ranks_from_scores(static),
                          "topsis_rank": ranks_from_scores(topsis_cc)}
                         ).sort_values("dashboard_ahp_rank").reset_index(drop=True)
    bench.to_csv(os.path.join(RES_DIR, "benchmarking.csv"), index=False)
    rho_static = spearmanr(sc["ahp"], static).correlation
    rho_topsis = spearmanr(sc["ahp"], topsis_cc).correlation
    print(f"Spearman rho  dashboard vs static={rho_static:.2f}  vs TOPSIS={rho_topsis:.2f}")

    # scarring (compositional share) + exposure level + rho-sensitivity
    scar, level = scarring_scores(GRADED_T2, w_ahp)
    scar_df = pd.DataFrame({"country": COUNTRIES, "scarring": scar, "exposure_level": level}
                           ).sort_values("scarring", ascending=False)
    scar_df.to_csv(os.path.join(RES_DIR, "scarring_scores.csv"), index=False)
    scar_sens, scar_sens_diag = scarring_sensitivity(GRADED_T2, w_ahp, B=2000, seed=SEED)
    scar_sens.to_csv(os.path.join(RES_DIR, "scarring_sensitivity.csv"), index=False)
    print(f"Scarring rho-sensitivity: median Spearman vs baseline = "
          f"{scar_sens_diag['spearman_median']:.3f} (5th pct {scar_sens_diag['spearman_p05']:.3f})")

    # dynamics t2 vs t3
    t2 = {c: float(sc.set_index("country").loc[c, "ahp"]) for c in COUNTRIES}
    active_t3 = np.array([1, 1, 0, 0, 1, 1, 0], dtype=bool)
    t3 = {}
    for c in COUNTRIES:
        row = np.array([GRADED_T3[c].get(ch, 0.0) for ch in CHANNELS])
        t3[c] = float(stage_scores(row.reshape(1, -1), w_ahp, active_t3)[0])
    dyn = pd.DataFrame({"country": COUNTRIES, "t2_ahp": [t2[c] for c in COUNTRIES],
                        "t3_ahp": [t3[c] for c in COUNTRIES]})
    dyn["t2_rank"] = ranks_from_scores(dyn["t2_ahp"].to_numpy())
    dyn["t3_rank"] = ranks_from_scores(dyn["t3_ahp"].to_numpy())
    dyn.to_csv(os.path.join(RES_DIR, "dynamics_t2_t3.csv"), index=False)

    # set operations
    sets = {ch: high_risk_set(GRADED_T2, j, 1.0) for j, ch in enumerate(CHANNELS)}
    core = priority_set(OIL_THR, FX_CUTOFF)
    fe5 = sets["e5"]
    pairs = [("e1", "e5"), ("e5", "e6"), ("e1", "e6"), ("e1", "e7"),
             ("e3", "e4"), ("e4", "e7"), ("e2", "e5"), ("e3", "e5")]
    lines = ["High-risk sets F(e_j) at t2 (score = 1.0):"]
    for ch in CHANNELS:
        lines.append(f"  F({ch}) = {sorted(sets[ch]) if sets[ch] else 'empty'}")
    lines.append("\nResilience complements:")
    for ch in ["e1", "e5"]:
        lines.append(f"  R({ch}) = {sorted(complement(sets[ch]))}")
    lines.append("\nDecision-relevant pairwise intersections:")
    for a, b in pairs:
        inter = sorted(sets[a] & sets[b])
        lines.append(f"  F({a}) ∩ F({b}) = {inter if inter else 'empty'}")
    lines.append(f"\nPriority core F(e1)∩F(e5) = {sorted(core)}")
    lines.append(f"F(e5)                     = {sorted(fe5)}")
    lines.append(f"Oil filter removes        = {sorted(fe5 - core)}  (oil-resilient, reserve-thin)")
    lines.append("\nReserve-cutoff sensitivity F(e1) ∩ F(e5^<tau):")
    thr_rows = []
    for tau in [2.0, 2.5, 3.0, 3.5, 4.0]:
        s = sorted(priority_set(OIL_THR, tau))
        thr_rows.append({"tau": tau, "priority_set": ";".join(s), "size": len(s)})
        lines.append(f"  tau={tau}: {s} (size {len(s)})")
    pd.DataFrame(thr_rows).to_csv(os.path.join(RES_DIR, "threshold_sensitivity.csv"), index=False)
    with open(os.path.join(RES_DIR, "set_operations.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Priority core:", sorted(core))
    print("Oil filter removes (reserve-thin, oil-resilient):", sorted(fe5 - core))

    # bootstraps
    rank_tbl, set_tbl, exact_core = bootstrap(GRADED_T2, w_ahp, w_eq, w_ent, B=2000, seed=SEED)
    rank_tbl.to_csv(os.path.join(RES_DIR, "bootstrap_ranks.csv"), index=False)
    set_tbl.to_csv(os.path.join(RES_DIR, "bootstrap_set_membership.csv"), index=False)
    print(f"Bootstrap exact-core recurrence = {exact_core:.2f}")

    # schedule sensitivity
    sched = schedule_sensitivity(GRADED_T2, w_ahp)
    sched.to_csv(os.path.join(RES_DIR, "schedule_sensitivity.csv"), index=False)

    # back-test
    bt_df, bt_stats = backtest(core)
    bt_df.to_csv(os.path.join(RES_DIR, "backtest_concordance.csv"), index=False)
    print(f"Back-test: core precision = {bt_stats['precision']:.2f}, recall = {bt_stats['recall']:.2f}; "
          f"routed elsewhere = {bt_stats['deep_routed_elsewhere']}")

    # regression (sidelined / deferred)
    with open(os.path.join(RES_DIR, "regression_summary.txt"), "w", encoding="utf-8") as f:
        f.write(run_regression(PANEL_CSV))

    # --- further checks ------------------------------------------------------ #
    # (8) external-index benchmarking (INFORM / EVI / ND-GAIN)
    ext_tbl, ext_diag = external_benchmarking(sc["ahp"].to_numpy())
    ext_tbl.to_csv(os.path.join(RES_DIR, "external_benchmarking.csv"), index=False)
    print(f"External benchmarking Spearman rho: {ext_diag['spearman']}")

    # (9) sample-composition sensitivity (leave-k-out + add-in)
    lko_tbl, addin_tbl, comp_diag = sample_composition_sensitivity(seed=SEED)
    lko_tbl.to_csv(os.path.join(RES_DIR, "leave_k_out.csv"), index=False)
    addin_tbl.to_csv(os.path.join(RES_DIR, "addin_importers.csv"), index=False)
    print(f"Sample composition: leave-k-out min survival = {comp_diag['leave_k_out_min_survival']:.2f}; "
          f"add-in pairs preserving core = {comp_diag['addin_pairs_preserved']}")

    # (10) e7 informativeness
    e7_diag, e7_ops = e7_informativeness(GRADED_T2, w_ahp)
    with open(os.path.join(RES_DIR, "e7_informativeness.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps({**e7_diag, **e7_ops}, indent=2, default=str) + "\n")
    print(f"e7 informativeness: {e7_diag['e7_high_flags']} high flag(s) = {e7_diag['Fe7']}; "
          f"Spearman with/without e7 = {e7_diag['spearman_rank_with_vs_without_e7']:.2f}")

    # (4) e6-only perturbation of the transfer-routing group
    e6_diag = e6_transfer_sensitivity(GRADED_T2)
    with open(os.path.join(RES_DIR, "e6_transfer_sensitivity.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(e6_diag, indent=2, default=str) + "\n")
    print(f"e6 transfer sensitivity: transfer group mean Jaccard vs base = "
          f"{e6_diag['transfer_mean_jaccard_vs_base']:.2f}; financing core changed in "
          f"{e6_diag['financing_core_changed_frac']:.2f} of draws (should be 0.00)")

    # (7) realised-outcome validation: runs only on real H2-2026 data
    realised = load_realised_h2()
    rb_df, rb_diag = None, {"status": "PENDING: supply data/realised_h2.csv with real H2-2026 outcomes"}
    if realised is None:
        with open(os.path.join(RES_DIR, "realised_backtest_regression.txt"), "w", encoding="utf-8") as f:
            f.write("Realised-outcome validation: PENDING.\n"
                    "Supply real H2-2026 outcomes at data/realised_h2.csv (template: data/realised_h2_template.csv).\n"
                    "No outcome values are embedded in the script and no result is reported.\n")
        print("Realised-outcome validation: pending (no real-data file supplied)")
    else:
        labels = {"res_loss_ctrl": "res_loss ~ core + pre_reserves",
                  "res_loss_noctrl": "res_loss ~ core (no reserve control)",
                  "infl_core": "infl_h2 ~ core (inflation not in core def.)",
                  "infl_scarring": "infl_h2 ~ scarring + pre_reserves"}
        cores = [("revised", sorted(core)), ("registered", sorted(REGISTERED_CORE))]
        rb_diag = {}
        with open(os.path.join(RES_DIR, "realised_backtest_regression.txt"), "w", encoding="utf-8") as f:
            f.write("Realised-outcome validation on supplied H2-2026 data.\n")
            f.write("Reported for both cores, as committed in the OSF registration update.\n")
            f.write("Permutation p-values (B=10000 label reshuffles) accompany each focal coefficient.\n")
            for tag, cset in cores:
                df_k, models_k, diag_k = realised_backtest_regression(sc["ahp"].to_numpy(), cset, scar, realised)
                df_k.to_csv(os.path.join(RES_DIR, f"realised_backtest_data_{tag}_core.csv"), index=False)
                rb_diag[tag] = dict(core=cset, **diag_k)
                if tag == "revised":
                    rb_df = df_k
                f.write(f"\n######## {tag.upper()} CORE: {', '.join(cset)} ########\n\n")
                for yname, (tab, r2, pval) in models_k.items():
                    f.write(f"== {labels.get(yname, yname)}  (R^2 = {r2:.3f}, perm p = {pval:.3f}) ==\n")
                    f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n\n")
            f.write(json.dumps(rb_diag, indent=2, default=str) + "\n")
        print("Realised-outcome validation run on supplied data")

    # (11) auditable costing table for the financing core
    cost_tbl, cost_diag = costing_table()
    cost_tbl.to_csv(os.path.join(RES_DIR, "costing_core.csv"), index=False)
    print(f"Costing: financing-core combined rapid access ~ US$"
          f"{cost_diag['core_total_rapid_access_USDbn']:.1f} bn (100% of quota); "
          f"RST (capped) ~ US${cost_diag['core_total_RST_capped_USDbn']:.2f} bn")

    # figures: main
    fig_brent(); fig_weights(w_ahp, w_eq, w_ent); fig_scores(sc)
    fig_rankboot(rank_tbl, core, fe5); fig_setboot(set_tbl, core, fe5)
    fig_reserves(core, fe5); fig_slope(t2, t3, core, fe5); fig_scarring(scar_df, core, fe5)
    fig_scarringlevel(scar_df, core, fe5)
    # figures: revision additions
    fig_extbench(ext_tbl, ext_diag["core"])
    if rb_df is not None:
        fig_backtest(rb_df, core)
    # figures: supplementary
    fig_flowchart(); fig_channels(w_ahp); fig_stages(); fig_graded(); fig_euler(core, fe5); fig_scenario(core)

    summary = {
        "seed": SEED, "n_countries": len(COUNTRIES),
        "ahp": {k: float(v) for k, v in ahp_diag.items()},
        "spearman": {"dashboard_vs_static": float(rho_static), "dashboard_vs_topsis": float(rho_topsis)},
        "priority_core": sorted(core),
        "Fe5": sorted(fe5),
        "oil_filter_removes": sorted(fe5 - core),
        "priority_core_exact_recurrence": float(exact_core),
        "set_membership_freq": {r["country"]: float(r["membership_freq"]) for _, r in set_tbl.iterrows()},
        "backtest": bt_stats,
        "scarring_rho_sensitivity": scar_sens_diag,
        "external_benchmarking": ext_diag,
        "sample_composition_sensitivity": comp_diag,
        "e7_informativeness": e7_diag,
        "e6_transfer_sensitivity": e6_diag,
        "realised_validation": rb_diag,
        "costing_core": cost_diag,
        "figures_written": sorted(os.listdir(FIG_DIR)),
    }
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("-" * 56)
    print(f"Figures -> {os.path.relpath(FIG_DIR, ROOT)}/  ({len(summary['figures_written'])} PNGs)")
    print(f"Results -> {os.path.relpath(RES_DIR, ROOT)}/")
    print("Done.")


if __name__ == "__main__":
    main()
