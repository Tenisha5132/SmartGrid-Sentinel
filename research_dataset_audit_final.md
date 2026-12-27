# Final Research Dataset Audit — SmartGrid Sentinel

**Audit Date:** 2026-12-27  
**Workspace:** `/home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main`  
**Audit Scope:** Full read-only quantitative inspection of all 6 datasets on disk (`HAI 21.03`, `NYISO`, `CAISO`, `IEEE 14-Bus`, `CIC-IDS-2017`, and `PJM.xlsx`) and verification of `processed_data/`. No datasets were downloaded, deleted, renamed, or modified.

---

## 1. Consolidated Dataset Inventory

| # | Dataset | Local Path | Format & File Count | Total Disk Size | Total Records | 2024 Coverage (`2024-01-01`..`2024-12-31`) | Preprocessing Status |
|---|---|---|---|---:|---:|---|---|
| 1 | **HAI 21.03** (`test1`–`test5`, `train1`–`train3`) | [dataset/hai-21.03/](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/hai-21.03) | 8 CSVs (UTF-8, readable) | `722,891,984 B` (`689.40 MB`) | `1,323,608` (`402,005` labeled test + `921,603` pure-normal train) | **No** (`2020-07-07` to `2020-08-10`, 1 Hz ICS testbed) | **Completed** (`processed_data/centralized_split.npz`, `client_A/B/C`, `heldout_test.csv`, `hai_unsupervised_train.npz`) |
| 2 | **NYISO** (`pal`, `rtfuelmix`, `realtime_zone`) | [dataset/iso/nyiso/](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/iso/nyiso) | 36 CSVs (12/feed, readable) | `177,079,535 B` (`168.88 MB`) | `3,541,895` (`1,180,718` `pal` + `751,107` `rtfuelmix` + `1,610,070` `realtime_zone`) | **Yes — Full Year 2024** (`2024-01-01 00:00:00` to `2024-12-31 23:55:00` / `2025-01-01 00:00:00`) | **Completed** (`processed_data/iso/client_nyiso/`: `8,783` hourly rows) |
| 3 | **CAISO** (`SLD_FCST_ACTUAL`, `PRC_INTVL_LMP_RTM`) | [dataset/iso/caiso/](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/iso/caiso) | 125 CSVs (`32` load + `93` LMP, readable) | `154,670,703 B` (`147.51 MB`) | `912,262` (`384,646` `SLD_FCST` + `527,616` `PRC_INTVL_LMP`) | **Yes — Full Year 2024** (`2024-01-01 00:00:00Z` to `2024-12-31 23:55:00Z`) | **Completed** (`processed_data/iso/client_caiso/`: `8,783` hourly rows) |
| 4 | **IEEE 14-Bus** | [dataset/ieee14/case14.m](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/ieee14/case14.m) | 1 MATPOWER v2 `.m` file (readable) | `4,597 B` (`4.49 KB`) | 14 buses, 5 gens, 20 branches, 5 gencosts | **N/A** (static AC/DC network topology) | **Direct runtime use** via [ieee14_physics.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/digital_twin/ieee14_physics.py) |
| 5 | **CIC-IDS-2017** | [dataset/MachineLearningCSV/MachineLearningCVE/](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/MachineLearningCSV/MachineLearningCVE) | 8 CSVs + 1 ZIP (`235,102,953 B`) | `884,645,759 B` (`843.67 MB` CSVs) | `2,830,743` flows | **No** (July 2017 campus network capture) | **Not Run** (`processed_data/cicids/` absent; `ACTIVE_DATASET = "HAI"`) |
| 6 | **PJM (EIA-930 Workbook)** | [dataset/PJM.xlsx](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/PJM.xlsx) | 1 `.xlsx` workbook (9 sheets, readable) | `116,322,656 B` (`110.93 MB`) | `100,729` hourly rows (`4,197` daily rows) | **Yes — Full Year 2024** (`8,784` hourly rows; `8,783` valid load points) | **Completed for load** (`processed_data/iso/client_pjm/`: `8,783` hourly rows; subregion/fuel/interchange cols not extracted) |

---

## 2. Detailed Dataset-by-Dataset Verification

### 2.1 HAI 21.03 (`dataset/hai-21.03/`)
* **Provenance & Source:** ETRI / Affiliated Institute HIL-based Augmented ICS Security Dataset (`github.com/icsdataset/hai`), CC BY-SA 4.0.
* **Files Verified (8 CSVs, all readable):**
  * `test1.csv`: `23,774,845 B` | `43,201` rows | `84` cols | `2020-07-07 15:00:00`–`2020-07-08 03:00:00` | attacks: `629` (`P1=480, P2=149, P3=0`)
  * `test2.csv`: `64,866,411 B` | `118,801` rows | `84` cols | `2020-07-09 15:00:00`–`2020-07-11 00:00:00` | attacks: `3,449` (`P1=2414, P2=643, P3=238`)
  * `test3.csv`: `59,068,199 B` | `108,001` rows | `84` cols | `2020-07-13 00:00:00`–`2020-07-14 06:00:00` | attacks: `1,535` (`P1=1337, P2=372, P3=0`)
  * `test4.csv`: `21,605,478 B` | `39,601` rows | `84` cols | `2020-07-28 12:00:00`–`2020-07-28 23:00:00` | attacks: `1,157` (`P1=1035, P2=175, P3=360`)
  * `test5.csv`: `50,439,655 B` | `92,401` rows | `84` cols | `2020-07-30 10:50:00`–`2020-07-31 12:30:00` | attacks: `2,177` (`P1=1771, P2=525, P3=360`)
  * `train1.csv`: `117,962,845 B` | `216,001` rows | `84` cols | `2020-07-11 00:00:00`–`2020-07-13 12:00:00` | `0` attacks (pure normal)
  * `train2.csv`: `123,395,361 B` | `226,801` rows | `84` cols | `2020-07-31 22:00:00`–`2020-08-03 13:00:00` | `0` attacks (pure normal)
  * `train3.csv`: `261,779,190 B` | `478,801` rows | `84` cols | `2020-08-04 22:00:00`–`2020-08-10 11:00:00` | `0` attacks (pure normal)
* **Columns & Features (`84` total):** `time`, `79` physical process sensor/actuator tags (`P1` boiler, `P2` turbine, `P3` water treatment, `P4` HIL), and `4` ground-truth label columns (`attack`, `attack_P1`, `attack_P2`, `attack_P3`).
* **Data Quality:** `0` missing values, `0` Inf values, `0` duplicate rows across all 8 files.
* **Preprocessing & Suitability:** Completed via [preprocess_hai.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/preprocess_hai.py) with chronological per-file splitting (`279,900` train / `120,605` held-out test), 300-row temporal buffer, local client scaling (`client_A`, `client_B`, `client_C`), and `120,000` pure-normal samples in `hai_unsupervised_train.npz`. Fully suitable for supervised centralized, non-IID FL, unsupervised autoencoder, Digital Twin, and ARA mitigation experiments.

### 2.2 NYISO (`dataset/iso/nyiso/`)
* **Provenance & Source:** New York Independent System Operator Market Information System (`mis.nyiso.com/public`), downloaded via [download_iso.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/download_iso.py) with SHA-256 verification in [download_manifest.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/iso/download_manifest.json).
* **Files, Date Coverage & Columns (36 CSVs, all readable, 100% 2024 coverage):**
  * `nyiso_pal_202401.csv`..`202412.csv` (`12` files, `61,539,751 B`, `1,180,718` rows): `2024-01-01 00:00:00` to `2024-12-31 23:55:00`; cols `['Time Stamp', 'Time Zone', 'Name', 'PTID', 'Load']`; `11` load zones (`CAPITL`, `CENTRL`, `DUNWOD`, `GENESE`, `HUD VL`, `LONGIL`, `MHK VL`, `MILLWD`, `N.Y.C.`, `NORTH`, `WEST`).
  * `nyiso_rtfuelmix_202401.csv`..`202412.csv` (`12` files, `31,049,839 B`, `751,107` rows): `2024-01-01 00:05:00` to `2025-01-01 00:00:00`; cols `['Time Stamp', 'Time Zone', 'Fuel Category', 'Gen MW']`; `7` fuel categories.
  * `nyiso_realtime_zone_202401.csv`..`202412.csv` (`12` files, `84,489,945 B`, `1,610,070` rows): `2024-01-01 00:05:00` to `2025-01-01 00:00:00`; cols `['Time Stamp', 'Name', 'PTID', 'LBMP ($/MWHr)', 'Marginal Cost Losses ($/MWHr)', 'Marginal Cost Congestion ($/MWHr)']`; `15` zones/interfaces (`11` NYISO zones + `H Q`, `NPX`, `O H`, `PJM`).
* **Data Quality:** `0` missing, `0` Inf, `0` duplicate rows across all 36 CSVs. Contains **no native attack labels** (normal operational/market telemetry only).
* **Preprocessing & Suitability:** Preprocessed via [preprocess_iso.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/preprocess_iso.py) into [client_nyiso](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/processed_data/iso/client_nyiso) (`8,783` hourly rows: `6,124` train / `1,293` val / `1,294` test, 14 engineered features + controlled synthetic cyber-physical attack benchmarks). Note: `rtfuelmix` and `realtime_zone` LBMPs are present on disk but not yet ingested into the 14-feature load schema.

### 2.3 CAISO (`dataset/iso/caiso/`)
* **Provenance & Source:** California Independent System Operator OASIS Public API (`oasis.caiso.com/oasisapi/SingleZip`), SHA-256 verified in [download_manifest.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/dataset/iso/download_manifest.json).
* **Files, Date Coverage & Columns (125 CSVs, all readable, 100% 2024 coverage):**
  * `caiso_SLD_FCST_ACTUAL_*.csv` (`32` files, `59,335,575 B`, `384,646` rows): `2024-01-01 00:00:00+00:00` to `2024-12-31 23:00:00+00:00`; `14` cols (`INTERVALSTARTTIME_GMT`, `INTERVALENDTIME_GMT`, `LOAD_TYPE`, `OPR_DT`, `OPR_HR`, `OPR_INTERVAL`, `MARKET_RUN_ID`, `TAC_AREA_NAME`, `LABEL`, `XML_DATA_ITEM`, `POS`, `MW`, `EXECUTION_TYPE`, `GROUP`); `35` balancing/TAC areas (`CA ISO-TAC` + `34` sub-areas).
  * `caiso_PRC_INTVL_LMP_RTM_*.csv` (`93` files, `95,335,128 B`, `527,616` rows): `2024-01-01 00:00:00+00:00` to `2024-12-31 23:55:00+00:00`; `16` cols (`INTERVALSTARTTIME_GMT`, `INTERVALENDTIME_GMT`, `OPR_DT`, `OPR_HR`, `NODE_ID_XML`, `NODE_ID`, `NODE`, `MARKET_RUN_ID`, `LMP_TYPE`, `XML_DATA_ITEM`, `PNODE_RESMRID`, `GRP_TYPE`, `POS`, `MW`, `OPR_INTERVAL`, `GROUP`); `4` price components (`LMP`, `MCC`, `MCE`, `MCL`) at `TH_SP15_GEN-APND`.
* **Data Quality:** `0` missing, `0` Inf, `0` duplicate rows across all 125 CSVs. Contains **no native attack labels**.
* **Preprocessing & Suitability:** Preprocessed via [preprocess_iso.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/preprocess_iso.py) into [client_caiso](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/processed_data/iso/client_caiso) (`8,783` hourly rows: `6,124` train / `1,293` val / `1,294` test). Note: `PRC_INTVL_LMP_RTM` is on disk but not yet added as a feature.

### 2.4 IEEE 14-Bus (`dataset/ieee14/case14.m`)
* **Provenance & Source:** MATPOWER v2 format converted from UW PSTCA `ieee14cdf.txt`, BSD 3-Clause License (`4,597 B`).
* **Parsed Structure & Quality:** `mpc.bus` `(14, 13)` (`259.0 MW` / `73.5 MVAr` base load), `mpc.gen` `(5, 21)`, `mpc.branch` `(20, 13)`, `mpc.gencost` `(5, 7)`. All `20` branches have `rateA = 0` (unbounded in raw CDF; [ieee14_physics.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/digital_twin/ieee14_physics.py) enforces `max_branch_pu = 1.8`).
* **Suitability:** Verified and actively used for DC power flow, WLS state estimation, $\chi^2$ BDD, stealthy FDIA ($a = Hc$), and Digital Twin grid-limit checks.

### 2.5 CIC-IDS-2017 (`dataset/MachineLearningCSV/MachineLearningCVE/`)
* **Provenance & Source:** Canadian Institute for Cybersecurity (UNB) Intrusion Detection Evaluation Dataset (2017), extracted from `MachineLearningCSV.zip` (`235,102,953 B`).
* **Files & Records Verified (8 CSVs, `884,645,759 B`, `2,830,743` total rows, `79` cols):**
  * `Monday` (`529,918`), `Tuesday` (`445,909`), `Wednesday` (`692,703`), `Thursday-Morning` (`170,366`), `Thursday-Afternoon` (`288,602`), `Friday-Morning` (`191,033`), `Friday-Afternoon-DDos` (`225,745`), `Friday-Afternoon-PortScan` (`286,467`).
  * `15` label classes (`BENIGN`: `2,273,097`; `DoS Hulk`: `231,073`; `PortScan`: `158,930`; `DDoS`: `128,027`; etc.).
* **Data Quality Issues Observed:** **`1,358` NaN values**, **`4,376` Inf values**, **`256,479` duplicate rows**, one duplicate column (`Fwd Header Length.1`), and Windows-1252 `\x96` bytes in `Web Attack` labels (appearing as replacement char `\ufffd` under UTF-8).
* **Preprocessing & Suitability:** [preprocess.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/preprocess.py) handles cleaning, Inf/NaN removal, duplicate-column drop, and Windows-1252 label mapping, but **has not been executed** (`processed_data/cicids/` does not exist). Suitable only as an optional IT-packet intrusion track; 2017 campus IT traffic is secondary to the smart-grid cyber-physical tracks.

---

### 2.6 Deep-Dive Audit of `dataset/PJM.xlsx`

* **File Size & Format:** `116,322,656 B` (`110.93 MB`), OOXML `.xlsx` workbook, readable via XML streaming (`zipfile` + `xml.etree.ElementTree`).
* **Provenance & Identity Verdict:** **Confirmed U.S. EIA Form EIA-930 Electric Grid Monitor Balancing-Authority Workbook for `PJM` (`PJM Interconnection, LLC`).**
  * Evidence inside workbook: Sheet `Notes` states *"The information submitted by reporting entities is preliminary data and is made available 'as-is' by EIA"*; Sheet `BA Full Names` lists `69` EIA-930 Balancing Authorities; Sheet `Hourly Charts` labels `"PJM Interconnection, LLC (PJM)"` with data through `"12/23/2026"`; Sheet `Known Data Issues` references EIA ingestion batches (`PJMdaily1822015`, etc.).
  * **NOT equivalent to PJM Data Miner 2 (`hrl_load_metered` / `rt_hrl_lmps`):** `PJM.xlsx` uses EIA-930 Balancing-Authority accounting schemas (hourly demand, net generation, fuel mix, neighbor interchange, CO₂ estimates, and 20 subregional demand series) and contains **zero LMP / market price data** (`rt_hrl_lmps` / 5-min LMPs) and **no PJM billing-settlement zonal identifiers**.

#### Complete Inspection of All 9 Worksheets

| # | Worksheet Name | Visibility | Data Rows | Columns | Purpose & Findings |
|---:|---|---|---:|---:|---|
| 1 | **`Published Hourly Data`** | Visible | `100,729` | `108` (`A`–`DD`) | Core hourly PJM BA time series (`2015-07-01T05:00:00` to `2026-12-27T05:00:00` UTC). `0` duplicate UTC timestamps. **Contains `8,784` rows in 2024** (`47` missing raw `Demand`, `46` recoverable via `Imputed demand` $\rightarrow$ `8,783` valid hourly points). |
| 2 | **`Published Daily Data`** | Visible | `4,197` | `67` (`A`–`BO`) | Daily aggregated PJM BA series (`2015-07-01` to `2026-12-26`). `366` rows in 2024; `7` missing `Demand` overall. |
| 3 | **`BA Full Names`** | **Hidden** | `69` | `2` (`BA Code`, `BA Name`) | Lookup dictionary of 69 EIA Balancing Authority codes (`AEC`..`WWA`). |
| 4 | **`Hourly Charts`** | Visible | `361` | ~`103` | Pre-computed rolling 7-day / 3-day-prior chart tables through `12/23/2026`. |
| 5 | **`Daily Charts`** | Visible | `367` | ~`63` | Pre-computed daily chart tables for PJM. |
| 6 | **`Known Data Issues`** | Visible | `100,729` | `191` (`A`–`FI`) | Row-aligned EIA automated QA/QC flags (`Missing DIBA`, `D range error`, `Balance NG D TI`, `Pair mismatch`, `UTC mismatch`, source file IDs). |
| 7 | **`Notes`** | Visible | `223` | `1`–`2` | EIA legal disclaimer and EIA-930 methodology/imputation documentation. |
| 8 | **`Imbalance Thresholds`** | Visible | `15` | `5` (`A`–`E`) | BA validation tolerances (`Acceptable NG D TI / TI DIBA / NG by energy source / D by subregion imbalance` = `10` for `PJM`). |
| 9 | **`Range Thresholds`** | Visible | `15` | `4` (`A`–`D`) | BA min/max plausibility bounds (e.g., `Acceptable demand forecast range`: `0` to `229,335`). |

#### Column Mapping in `Published Hourly Data` (`108` Columns)

| Category | Exact Column Names | Overall Missing (of `100,729`) | Notes |
|---|---|---|---|
| **Timestamps & Metadata** | `BA`, `UTC time`, `Local date`, `Hour`, `Local time`, `Time zone`, `Generation only?` | `0` across all 7 | `UTC time` stored as Excel serial float (`epoch 1899-12-30`). |
| **Demand** | `Demand forecast`, `Demand`, `Imputed demand`, `Adjusted demand` | `384` / `291` / `100,461` / `30` | `Imputed demand` only populated where `Demand` was imputed; `Adjusted demand` misses only `30` rows total. In **2024**: `47` missing `Demand`, `46` filled by `Imputed demand`. |
| **Subregional Demand (20 zones)** | `Subregion AP`, `AEP`, `ATSI`, `AE`, `BC`, `CE`, `DAY`, `DPL`, `DOM`, `DEOK`, `DUQ`, `EKPC`, `JC`, `ME`, `PE`, `PN`, `PL`, `PEP`, `PS`, `RECO` | `28,374` each | Subregional EIA-930 reporting began mid-2018 (~`72,355` populated rows, covering 2024). |
| **Generation Totals** | `Net generation`, `Imputed net generation`, `Adjusted net generation`, `Positive Generation`, `Consumed Electricity` | `316` / `100,439` / `30` / `28,260` / `28,414` | `Adjusted net generation` covers `99.97%` of all hours. |
| **Fuel Mix (`NG:*`, plus `Imputed`/`Adjusted` variants)** | `NG: COL`, `NG: NG`, `NG: NUC`, `NG: OIL`, `NG: WAT`, `NG: SUN`, `NG: WND`, `NG: OTH` (active); `NG: GEO`, `NG: PS`, `NG: SNB`, `NG: WNB`, `NG: BAT`, `NG: OES`, `NG: UES`, `NG: UNK` (empty) | Active: ~`28,260`–`28,265` (pre-mid-2018); Empty cols: `100,729` (100% null) | Fuel-mix reporting started mid-2018; 2024 fuel mix is populated for active sources. |
| **Interchange** | `Total interchange`, `Imputed total interchange`, `Adjusted total interchange`; Neighbor BAs: `CPLE`, `CPLW`, `DUK`, `LGEE`, `MISO`, `NYIS`, `OVEC`, `TVA` | Total: `315`; Neighbors: `446`–`4,956` (`OVEC`: `70,854`) | Covers all major PJM border ties including `NYIS` (`NYISO`) and `MISO`. |
| **CO₂ Emissions** | `CO2 Factor: COL/NG/OIL`, `CO2 Emissions: COL/NG/OIL/Other`, `Generated/Imported/Exported/Consumed`, `Intensity` | `26,676`–`28,422` | Derived EIA hourly emissions estimates (mid-2018 onward). |

---

## 3. Verified Dataset Readiness Table

| Dataset | Existence & Readability | Data Quality Checked | 2024 Coverage | Processed Splits Ready | Experiment Suitability |
|---|---|---|---|---|---|
| **HAI 21.03** | Verified (`8` CSVs, `689.4 MB`) | Pass (`0` NaN/Inf/dup) | N/A (2020 ICS) | **Yes** (`client_A/B/C`, `centralized_split.npz`, `heldout_test.csv`, `hai_unsupervised_train.npz`) | **Ready** — Primary real cyberattack & DT/ARA benchmark |
| **NYISO** | Verified (`36` CSVs, `168.9 MB`) | Pass (`0` NaN/Inf/dup; no native attack labels) | **Yes** (Full 2024) | **Yes** (`client_nyiso`: `8,783` hrs, load-only 14 features) | **Ready** — Real ISO Client #1 |
| **CAISO** | Verified (`125` CSVs, `147.5 MB`) | Pass (`0` NaN/Inf/dup; no native attack labels) | **Yes** (Full 2024) | **Yes** (`client_caiso`: `8,783` hrs, load-only 14 features) | **Ready** — Real ISO Client #2 |
| **PJM (`PJM.xlsx`)** | Verified (`9` sheets, `110.9 MB`) | Pass (`0` dup UTC; `47` raw 2024 `Demand` missing, `46` imputed $\rightarrow$ `8,783` hrs; no native attack labels) | **Yes** (Full 2024 inside 2015–2026) | **Yes (load-only)** (`client_pjm`: `8,783` hrs; `subzone_dispersion = 0.0`) | **Ready with caveat** — Valid EIA-930 PJM load client #3; lacks LMP prices & `preprocess_iso.py` ignores its 20 `Subregion *` cols |
| **IEEE 14-Bus** | Verified (`1` `.m`, `4.5 KB`) | Pass (`rateA = 0` handled in code) | N/A (static topology) | **Yes** (direct parser) | **Ready** — WLS state estimation, $\chi^2$ BDD & stealthy FDIA ($a = Hc$) |
| **CIC-IDS-2017** | Verified (`8` CSVs, `843.7 MB`) | **Raw dirty** (`1,358` NaN, `4,376` Inf, `256,479` dup; `\x96` labels) | N/A (2017 IT traffic) | **No** (`processed_data/cicids/` absent) | **Optional** — Requires running `preprocess.py` if used |

---

## 4. Missing Datasets or Features

1. **Missing Native Market Pricing (`LMP`) for PJM (`PJM Data Miner 2`):**
   * `NYISO` has `nyiso_realtime_zone` LBMPs (`$/MWHr`) and `CAISO` has `PRC_INTVL_LMP_RTM` (`LMP`/`MCC`/`MCE`/`MCL`), whereas `PJM.xlsx` (EIA-930) has **no LMP price columns**. Only needed if your experiments require a symmetric `Load + LMP` feature set across all 3 ISOs (for which `PJM Data Miner 2` `rt_hrl_lmps` would be required).
2. **Missing Native Cyberattack Labels in ISO Datasets (`NYISO`, `CAISO`, `PJM`):**
   * All three ISO datasets are clean operational grid telemetry with zero ground-truth cyberattack labels. Any attacks on the ISO track (`FDIA`, `Scaling`, `Replay`, `Spike`) are controlled synthetic injections generated by [preprocess_iso.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/preprocess_iso.py) / [ieee14_physics.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/digital_twin/ieee14_physics.py) and must be labeled as such in the paper.
3. **Optional Hardware PMU / Relay Dataset (Not Present):**
   * Datasets such as the ORNL / Mississippi State Power System Attack Dataset are absent; optional only if reviewers request hardware synchrophasor traces beyond HAI 21.03 + IEEE 14-Bus FDIA.

---

## 5. Pending Preprocessing Tasks

1. **Extract PJM's 20 Subregions in `preprocess_iso.py` (Optional Enhancement):**
   * Currently [preprocess_iso.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/preprocessing/preprocess_iso.py) extracts `Demand` (total PJM MW) from `PJM.xlsx` and sets `subzone_dispersion = 0.0`, even though `Published Hourly Data` contains `20` PJM subregion load columns (`Subregion AP`..`Subregion RECO`) throughout 2024. Computing `pstdev` across those 20 subregions would make PJM's `subzone_dispersion` feature fully symmetric with NYISO (11 zones) and CAISO (34 sub-TACs).
2. **Impute/Interpolate the Single Missing 2024 Hour in PJM/NYISO/CAISO (`8,783` vs `8,784` leap-year hours):**
   * `2024` has `8,784` hours; each ISO currently has `8,783` valid hourly points. Check/align exact UTC timestamps if strict timestamp-by-timestamp cross-ISO coupling is needed.
3. **Ingest NYISO & CAISO Fuel Mix / LMP Feeds (Optional):**
   * `nyiso_rtfuelmix`, `nyiso_realtime_zone`, and `caiso_PRC_INTVL_LMP_RTM` are verified on disk but unused by the 14-feature pipeline in `preprocess_iso.py`.
4. **Run `preprocessing/preprocess.py` for CIC-IDS-2017 (Only if Including IT Track):**
   * Currently `processed_data/cicids/` does not exist; required only if you plan to evaluate the 15-class CIC-IDS-2017 track (note `config/settings.py` has `ACTIVE_DATASET = "HAI"`).

---

## 6. Recommendation: Are Existing NYISO and CAISO Datasets Sufficient for Two-Client FL Experiments?

**Yes — `NYISO` and `CAISO` are fully sufficient for clean, symmetric two-client Federated Learning experiments.**

* **Why they are sufficient:** Both datasets are 100% present and verified for the entire 2024 calendar year (`2024-01-01` to `2024-12-31`), have `0` missing values, `0` Inf values, and `0` duplicates, contain genuine sub-regional breakdown (`11` NYISO zones vs. `34` CAISO sub-TACs) for non-zero `subzone_dispersion`, and **both include 2024 real-time nodal/zonal LMP price feeds** (`nyiso_realtime_zone` and `caiso_PRC_INTVL_LMP_RTM`) in addition to load. They also represent genuinely non-IID physical grid regimes (NYISO hydro/nuclear/gas load vs. CAISO solar duck-curve & TAC profile).
* **How `PJM.xlsx` fits in:** With `PJM.xlsx` now on disk covering `8,783` hourly load points across 2024, you can run **3-client load-based FL (`NYISO` + `CAISO` + `PJM`)** immediately (as already preprocessed in `processed_data/iso/`), while using **`NYISO` + `CAISO` alone** whenever an experiment requires **market LMP features** or strict 2-client symmetry without mixing EIA-930 and ISO portal schemas. Note that Byzantine aggregators requiring $n \ge 2f + 3$ (such as Multi-Krum) still require partitioning the ISOs into $\ge 5$ sub-clients (e.g., 6 chronological or zonal sub-clients) regardless of whether 2 or 3 ISOs are used.
