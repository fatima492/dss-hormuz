# Data sources and provenance

Every numeric input to `dss_hormuz.py` is listed here with its source, vintage and the
file that holds the raw value. `python verify_data.py` checks that the values embedded
in the code match these files and recomputes the derived anchors.

Decision cut-off for the blockade stage (t2): **31 March 2026**. All inputs used for
routing were public before that date.

| Input (code name) | Used for | Source | Vintage | Retrieved | File |
|---|---|---|---|---|---|
| `RESERVES` | channel e5 (months of import cover) | World Bank WDI, indicator `FI.RES.TOTL.MO` (built from IMF International Financial Statistics), api.worldbank.org | 2024 values (2023 and 2025 also stored) | 2026-12-09 | `data/sources/reserves_months_of_imports_worldbank.csv` |
| `OIL_DEP` | channel e1 (net oil-import share) | Energy Institute, *Statistical Review of World Energy 2025*: oil production and consumption in TWh, via Our World in Data grapher series `oil-production-by-country` and `oil-consumption-by-country` | 2024 | 2026-12-09 | `data/sources/oil_production_consumption_energy_institute_2024.csv` |
| `DISTRESS` | channel e2 (deep = 1, mild = 0.5, none = 0) | IMF press releases and country reports; market reports (one URL per economy) | status at 31 Mar 2026 | 2026-12 | `data/sources/distress_status_2026-03-31.csv` |
| `INFORM` | external benchmark only | INFORM Risk Index 2026 (EC JRC / DRMKC), headline score 0-10; official JRC workbook `INFORM_Risk_2026_v072.xlsx` (release 31 March 2026, v0.7.2), sheet "INFORM Risk 2026 (a-z)" | 2026 edition | 2026-12-12 | `data/sources/external_indices.csv` (workbook: `data/INFORM_Risk_2026_v072.xlsx`) |
| `EVI` | external benchmark only | UN Committee for Development Policy, Economic and Environmental Vulnerability Index, 2024 triennial review (`ldc_data.xlsx`, sheet "2024", UN DESA LDC data page) | 2024 review | 2026-12-09 | `data/sources/evi_cdp_2024_triennial_review.csv` |
| `NDGAIN` | external benchmark only | ND-GAIN Country Index, vulnerability score (University of Notre Dame) | data year 2023 | 2026-12-08 | `data/sources/external_indices.csv` |
| `IMF_QUOTA_SDRMN`, `SDR_USD` | costing of the financing core | IMF country pages (quota in force at the cut-off); SDR ≈ US$1.33 | 2026 | 2026-12 | `data/sources/imf_quotas_sdr_millions.csv` |
| `BRENT_VALS` | Figure 1 (context only) | contemporaneous market reporting, 27 Feb - 19 Jun 2026 | 2026 | 2026 | in code |
| `GRADED_T2`, `GRADED_T3` | channels e3, e4, e6, e7 (judgement-coded with the rubric in Supplementary Table S4); e1, e2, e5 are overwritten mechanically | IEA / EIA energy mix, World Bank-KNOMAD remittances, FAO cereal dependency, national CPI weights | pre-cut-off | - | `data/graded_t2.csv`, `data/graded_t3.csv` |

## Mechanical grading rules

- e1: net oil-import share > 0.66 → 1; 0.33 to 0.66 → 0.5; below 0.33 → 0
- e5: reserve cover < 3 months → 1; 3 to < 5 → 0.5; 5 or more → 0 (persists into t3)
- e2: distress deep → 1; mild → 0.5; none → 0
- `OIL_DEP = max(0, 1 − production / consumption)`, rounded to 2 decimals
  (net exporters Ghana, Nigeria and Angola floor at 0)

## Model parameters set in code

`PERSIST` (channel persistence ρ), `STAGE_ACTIVE` (stage-activation schedule),
`FOOD_SHARE`, `OIL_THR = 0.66`, `FX_CUTOFF = 3.0`, AHP tier comparisons, `SEED = 2026`,
bootstrap size `B = 2000`. Each is justified in the manuscript and stress-tested in
`results/` (schedule, threshold, ρ and leave-k-out sensitivity).

`FOOD_SHARE` is the food-and-energy CPI weight used to band e6. Pakistan (0.45) and
Ghana (0.43) come from the national CPI baskets: Pakistan Bureau of Statistics,
*Methodology of Price Statistics, Base Year 2015-16* (urban and rural commodity weights)
and the September 2019 CPI press release (national food weight 34.58%); Ghana
Statistical Service, CPI release November 2025 (Food and Non-Alcoholic Beverages
42.7%, a lower bound once energy items are added). Accessed 12 December 2026. The other
values are rounded approximations. `FOOD_SHARE` is reported in Supplementary Table S2
(the `w_cpi` column) and the CPI-panel template; it informs the judgement-coded `e6`
band, and no computed result depends on it.

## Not included

- Realised H2-2026 outcomes (`data/realised_h2.csv`) and the monthly CPI panel
  (`data/cpi_panel.csv`) are not supplied; the corresponding tests run only when
  these files are added. Templates give the expected columns.
- The CDP workbook `ldc_data.xlsx` is not redistributed; the extracted 2024 values are
  in `data/sources/evi_cdp_2024_triennial_review.csv`.
