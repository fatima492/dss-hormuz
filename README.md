# Weight-free triage for the 2026 Strait of Hormuz energy shock

Reproducibility bundle for the paper:

> **Weight-Free Triage of Emergency Support for Import-Dependent Developing Economies in the 2026 Strait of Hormuz Shock**

A single script reproduces every quantitative result, table and figure in the
manuscript. The framework scores seven transmission channels (oil, external debt,
Gulf remittances, food, FX reserves, inflation pass-through, gas/LNG) on a graded
`{0, 0.5, 1}` scale across four conflict stages for **eighteen** import-dependent
economies, then routes policy via **weight-free set operations** rather than a single
fragile league table.

---

## Implementation notes

- **External debt (`e2`) is rule-derived.** It is assigned mechanically from each
  economy's documented sovereign-distress status (`DISTRESS`: deep = 1, mild = 0.5,
  none = 0). Status is set at the t2 cut-off (31 March 2026) by a severity rule:
  deep = default or distressed restructuring since 2020, or lost international
  bond-market access; mild = active or precautionary IMF arrangement, or a programme
  under negotiation; none = neither. Per-economy sources are in
  Supplementary Table S5 and in `data/sources/distress_status_2026-03-31.csv`.
- **`e1` and `e5` are read mechanically** off the numeric anchors (`OIL_DEP`,
  `RESERVES`); see `DATA_SOURCES.md` for the grading rules.
- **Ties are handled explicitly.** Scores are rounded to 10 decimals before ranking,
  and ranks are competition ranks (tied economies share the best rank), so results are
  identical across platforms.
- **RST costing is capped** at the lower of 150% of quota or SDR 1 billion.
- **No outcome data are embedded.** The validation test runs only on real H2-2026 data
  supplied at `data/realised_h2.csv` (blank template: `data/realised_h2_template.csv`).

## Method at a glance

- **Eighteen economies** spanning the oil-import-dependence range, so the oil filter
  `F(e1)` genuinely *refines* the FX-reserve set `F(e5)` instead of reducing to it. The
  core `{Ethiopia, Pakistan, Sri Lanka, Vietnam}` is a **strict** subset of `F(e5)`:
  reserve-thin but oil-resilient producers (**Bolivia**, **Ghana**) are removed by the
  oil filter and routed to debt relief.
- **Numeric anchors from public pre-cut-off data**: `RESERVES` = World Bank WDI
  `FI.RES.TOTL.MO` (2024, from IMF IFS); `OIL_DEP` = 1 - production/consumption from
  the Energy Institute Statistical Review 2025 (2024 volumes, via Our World in Data).
  The `e1` and `e5` grades are read mechanically off these anchors.
- **Scarring**: a per-channel persistence vector `rho_j` and a country
  `scarring_score` (persistence-weighted share of blockade exposure) operationalise the
  easing-vs-scarring distinction; the ranking is stable to `rho` perturbations
  (median Spearman 0.97).
- **Robustness**: rank and set-membership bootstraps, reserve-cutoff sensitivity,
  activation-schedule invariance of the core, and a partial concordance check against
  sovereign-distress status at the 31 March 2026 cut-off (precision 0.75, recall 0.43).
- **Judgement-coded channels** (`e3,e4,e6,e7`) are banded by one analyst from the
  coding rubric in Supplementary Table S4; every cell is in `data/graded_t2.csv`.
  The financing core does not depend on them (it uses only the numeric `e1,e5`
  anchors). A blind second coding is left to future work.
- **External benchmarking** against INFORM Risk Index 2026, the UN-CDP Economic
  Vulnerability Index and the ND-GAIN vulnerability component. `INFORM` holds the
  published 2026 headline scores (checked against the official JRC workbook on
  2026-12-12) and `NDGAIN` the published vulnerability scores (data year 2023,
  transcribed on 2026-12-08); `EVI` holds the CDP 2024 triennial-review values,
  transcribed on 2026-12-09.
- **Sample-composition sensitivity**: leave-`k`-out (`k=1,2,3`) and add-in
  (8 plausible importers, singly and in all pairs) leave the core intact
  (survival 1.00; 28/28 pairs preserved).
- **e7 informativeness**: the gas/LNG channel raises one high-risk flag (Jordan);
  Spearman rank with/without `e7` is 0.98; the core does not use it.
- **e6 transfer sensitivity**: an aggressive `e6`-only perturbation (each 0.5 cell
  re-coded to 0 or 1 with probability 0.5; each 1.0 cell softened to 0.5 with
  probability 0.25) churns the targeted-transfer group F(e1)∩F(e6) (members survive in
  74-76% of draws; mean Jaccard 0.55 with baseline) while the financing core is
  unchanged in 100% of draws.
- **Realised-outcome validation (pre-registered, pending)**: OLS (HC1) with
  permutation p-values (B=10,000). Runs only when `data/realised_h2.csv` is supplied
  with columns `country,res_loss,infl_h2,pre_reserves`.
- **Auditable costing**: financing-core rapid access sized from IMF quotas
  (RFI/RCF at 100% of quota) ≈ US$5.4 bn; RST (capped) ≈ US$4.41 bn.
- **Transmission**: no oil→CPI point estimates are reported; an identified
  local-projection design is specified for the full-year panel.

## Repository structure

```
Reproducibility/
├── dss_hormuz.py              # complete implementation (one file, seed 2026)
├── verify_data.py             # checks every embedded input against data/sources
├── run_all.py                 # one command: verify -> run -> compare with expected/
├── requirements.txt           # pinned versions used for the reported results (Python 3.12+)
├── requirements-py310-311.txt # tested alternative for Python 3.10 / 3.11
├── run_on_windows.bat         # one-click Windows run (log: windows_run_log.txt)
├── README.md · DATA_SOURCES.md · LICENSE (MIT) · .gitignore
├── assets/fonts/              # Font Awesome Free solid font for Supplementary Figs. S1-S2
│   ├── fa-solid-900.ttf
│   └── FONT-AWESOME-LICENSE.txt
├── data/
│   ├── sources/               # raw public inputs with provenance
│   │   ├── reserves_months_of_imports_worldbank.csv
│   │   ├── oil_production_consumption_energy_institute_2024.csv
│   │   ├── evi_cdp_2024_triennial_review.csv
│   │   ├── external_indices.csv               # INFORM 2026, EVI 2024, ND-GAIN 2023
│   │   ├── distress_status_2026-03-31.csv     # status, basis, citation key, URL
│   │   └── imf_quotas_sdr_millions.csv
│   ├── graded_t2.csv          # graded matrix at the blockade stage (as used)
│   ├── graded_t3.csv          # graded matrix at the re-routing stage (as used)
│   ├── INFORM_Risk_2026_v072.xlsx # official JRC INFORM 2026 workbook (source of INFORM)
│   ├── realised_h2_template.csv   # schema for the pre-registered validation test
│   └── cpi_panel_template.csv     # schema for the deferred transmission regression
├── preregistration/
│   ├── OSF_preregistration.txt   # registered test (osf.io/u49qp), as registered
│   └── OSF_update_note.txt       # dated update of 12 December 2026, as posted on OSF
├── expected/summary.json      # headline outputs of the reported run
├── figures/                   # 16 PNG figures at 600 dpi (regenerated; see the map below)
└── results/                   # CSV / TXT / JSON outputs (regenerated)
```

## Where each figure and table appears in the paper

| File in `figures/` | Main text | File in `figures/` | Supplementary Material |
|---|---|---|---|
| `fig_brent.png` | Figure 1 | `fig_flowchart.png` | Fig. S1 |
| `fig_rankboot.png` | Figure 2 | `fig_channels.png` | Fig. S2 |
| `fig_reserves.png` | Figure 3 | `fig_stages.png` | Fig. S3 |
| `fig_setboot.png` | Figure 4 | `fig_graded.png` | Fig. S4 |
| `fig_scarring.png` | Figure 5 | `fig_weights.png` | Fig. S5 |
| `fig_scarringlevel.png` | Figure 6 | `fig_scores.png` | Fig. S6 |
| `fig_slope.png` | Figure 7 | `fig_extbench.png` | Fig. S7 |
| | | `fig_euler.png` | Fig. S8 |
| | | `fig_scenario.png` | Fig. S9 |

Result files map to the tables as follows: `set_operations.txt` (Table 4),
`threshold_sensitivity.csv` (Table 5), `external_benchmarking.csv` (Table 6),
`costing_core.csv` (Table 8); `schedule_sensitivity.csv` (Table S1), `scores_t2.csv`
(Table S6), `benchmarking.csv` (Table S7), `bootstrap_ranks.csv` (Table S8),
`bootstrap_set_membership.csv` (Table S9), `scarring_scores.csv` (Table S10),
`scarring_sensitivity.csv` (Table S11), `leave_k_out.csv` and `addin_importers.csv`
(Table S12).

## Quick start

Requires Python 3.10 or newer (3.12+ recommended). Run the commands from this folder.

**Windows (PowerShell or the VS Code terminal)**

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # Python 3.10/3.11: requirements-py310-311.txt
.venv\Scripts\python run_all.py                    # verify inputs, run, compare with expected/
.venv\Scripts\python run_all.py --paper ..\Paper   # also refresh the paper's figures and build both PDFs
```

Calling `.venv\Scripts\python` directly avoids activating the environment, which
PowerShell blocks by default ("running scripts is disabled on this system").
Alternatively, double-click `run_on_windows.bat`: it creates `.venv`, installs the right
requirements file for your Python version, runs `run_all.py` and writes everything to
`windows_run_log.txt`.

**macOS / Linux**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Python 3.10/3.11: requirements-py310-311.txt
python run_all.py
python run_all.py --paper ../Paper
```

**VS Code.** Open this `Reproducibility` folder itself (File > Open Folder), create the
environment as above, choose *Python: Select Interpreter* > `.venv`, then open
`run_all.py` and click *Run Python File*.

`python dss_hormuz.py` alone runs the pipeline; a full run takes under a minute on a
laptop. Building the PDFs (`manuscript_SEPS.pdf`, `supplementary.pdf`) needs a LaTeX distribution (MiKTeX or TeX Live) with
`pdflatex` and `bibtex` on the PATH; without one, `--paper` copies the figures and skips
the PDF. Every stochastic step is seeded (`SEED = 2026`), so `results/summary.json`
matches `expected/summary.json` (tested on Windows 10 with Python 3.15 and on Linux
with Python 3.13, both with the pinned versions, and on Python 3.11 with
`requirements-py310-311.txt`). Other platforms may
differ in the last one or two digits of a few floating-point values in `results/`
(e.g. AHP weights at the 16th decimal); the comparison in `run_all.py` allows for this,
and no reported number changes.
Supplementary Fig. S1 (pipeline) and Fig. S2 (channel taxonomy) use icons from Font Awesome
Free 6 (icons CC BY 4.0, font SIL OFL 1.1), bundled in `assets/fonts/`.

## Pre-registration

The realised-outcome test is registered on OSF: <https://osf.io/u49qp>. The registered
text is in `preregistration/OSF_preregistration.txt`, unchanged. The registration was
made with earlier data anchors and names the financing core {Ethiopia, Pakistan,
Zambia}; the current public anchors give {Ethiopia, Pakistan, Sri Lanka, Vietnam}. As
stated in the registration update, the test is reported for both cores:
`REGISTERED_CORE` in `dss_hormuz.py` holds the registered one, and when
`data/realised_h2.csv` is supplied the script writes both sets of results to
`results/realised_backtest_regression.txt`. No outcome data are included.

## Headline reproducible results

- AHP consistency ratio CR ≈ 0.003.
- `F(e1) ∩ F(e5) = {Ethiopia, Pakistan, Sri Lanka, Vietnam}`, a strict subset of
  `F(e5)`, which also contains Bolivia and Ghana.
- `F(e2) ∩ F(e5) = {Bolivia, Ethiopia, Ghana, Pakistan, Sri Lanka}`: five of the six
  reserve-critical economies are in deep sovereign distress (Vietnam is not).
- Set-membership frequency over `B=2000` draws: Ethiopia 0.99 and Vietnam 0.81 (firm);
  Pakistan 0.59 and Sri Lanka 0.58 (borderline: 2.85 and 2.87 months against the
  3-month floor); Bangladesh 0.46, Zambia 0.36; oil-resilient producers 0. Exact core
  7%. No exact country rank is robust (Pakistan and Sri Lanka median 2, interval [1,4]).
- Under the AHP prior the top three are Pakistan, Sri Lanka and Ethiopia; under equal
  weights Pakistan, Sri Lanka, Jordan and Tunisia tie for first.
- Scarring highest for Ghana (0.86) and Bolivia (0.77), then the core; lowest for
  breadth-exposed importers (India and the Philippines 0.38).
- Concordance check precision 0.75, recall 0.43.

## Integrity notes

- **Transmission regression**: deferred by design; runs only if a realised monthly
  panel is supplied at `data/cpi_panel.csv`. No inflation values are fabricated.
- **Realised-outcome validation**: runs only on real data at `data/realised_h2.csv`.
  No outcome values are embedded, and the manuscript reports no estimate.
- **External indices**: `INFORM`, `EVI` and `NDGAIN` are the published values (sources
  in `DATA_SOURCES.md`). INFORM values match the official JRC workbook
  (`INFORM_Risk_2026_v072.xlsx`, release 31 March 2026).
- **Distress status** (`DISTRESS`, which determines `e2`) follows the severity rule at
  the 31 March 2026 cut-off; each label is sourced in Supplementary Table S5.

## Citation
If you use this framework or code, please cite the manuscript. A BibTeX entry will be added once publication details are final.

## License

MIT — see [LICENSE](LICENSE).
