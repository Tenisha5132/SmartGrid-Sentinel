# Research Dataset & Methodology Audit

**Target Paper Title:** *Federated Learning-Based Cyberattack Detection and Resilient Smart Grid Security Using Digital Twin Technology*  
**Audit Date:** 2026-12-23  
**Scope:** Dataset acquisition verification, quantitative validation, journal suitability audit, gap analysis, and prioritized experimental plan.

---

## 1. Successfully Downloaded Datasets

Four of the five target datasets are present on disk and verified in `dataset/`. No existing model architecture or project source files were altered during this audit.

| # | Dataset | Original Source | Local Path | Files | Total Size | Total Records | Attack Labels? | License / Usage Terms |
|---|---|---|---|---|---:|---:|---|---|
| 1 | **NYISO** (`pal`, `rtfuelmix`) | NYISO Market Information System (`https://mis.nyiso.com/public/`) | `dataset/iso/nyiso/` | 6 CSVs | 22.25 MB (23,329,459 B) | 486,436 | No (normal operational telemetry only) | NYISO public MIS postings; governed by NYISO tariff & copyright notices (non-commercial research OK; commercial repackaging restricted) |
| 2 | **CAISO** (`SLD_FCST`, `PRC_INTVL_LMP`) | CAISO OASIS Public API (`https://oasis.caiso.com/oasisapi/SingleZip`) | `dataset/iso/caiso/` | 26 CSVs | 29.62 MB (31,056,390 B) | 183,229 | No (normal operational & market telemetry only) | CAISO public service data (CA Public Records Act spirit); provided "as is", retain notices, no CAISO IP transfer |
| 4 | **HAI 21.03** (`test1`–`test5`) | ETRI / Affiliated Institute (`https://github.com/icsdataset/hai`) | `dataset/hai-21.03/` | 5 CSVs | 209.57 MB (219,754,588 B) | 402,005 | **Yes** (`attack`, `attack_P1`, `attack_P2`, `attack_P3`) | **CC BY-SA 4.0** (attribution + ShareAlike required) |
| 5 | **IEEE 14-Bus** (`case14.m`) | MATPOWER (`https://raw.githubusercontent.com/MATPOWER/matpower/master/data/case14.m`, converted from UW PSTCA `ieee14cdf.txt`) | `dataset/ieee14/case14.m` | 1 `.m` file | 4.49 KB (4,597 B) | 14 buses, 5 gens, 20 branches, 5 gencosts | No (static AC power-flow topology model) | **BSD 3-Clause License** (MATPOWER) |

Download manifest and SHA-256 checksums for ISO downloads are stored in `dataset/iso/download_manifest.json`.

### Detailed Quantitative Validation

#### 1.1 NYISO (New York Independent System Operator)
* **Files & Feeds:**
  * `nyiso_pal_202406.csv`, `202407.csv`, `202408.csv` (14.79 MB, **297,275 rows**): 5-minute Real-Time Actual Load across 11 NYISO zones (`CAPITL`, `CENTRL`, `DUNWOD`, `GENESE`, `HUD VL`, `LONGIL`, `MHK VL`, `MILLWD`, `N.Y.C.`, `NORTH`, `WEST`).
  * `nyiso_rtfuelmix_202406.csv`, `202407.csv`, `202408.csv` (7.46 MB, **189,161 rows**): 5-minute generation by 7 fuel categories (`Dual Fuel`, `Hydro`, `Natural Gas`, `Nuclear`, `Other Fossil Fuels`, `Other Renewables`, `Wind`).
* **Columns:**
  * `pal` (5): `Time Stamp`, `Time Zone`, `Name`, `PTID`, `Load`
  * `rtfuelmix` (4): `Time Stamp`, `Time Zone`, `Fuel Category`, `Gen MW`
* **Date Range & Sampling Frequency:** `2024-06-01 00:00:00` to `2024-08-31 23:55:00` (`rtfuelmix` ends `2024-09-01 00:00:00`); **5-minute** interval.
* **Data Quality:** `0` missing/NaN/Inf cells; `0` exact duplicate rows.

#### 1.2 CAISO (California Independent System Operator)
* **Files & Feeds:**
  * `caiso_SLD_FCST_ACTUAL_*.csv` (7 files, 11.37 MB, **77,245 rows**): Actual integrated hourly load across `CA ISO-TAC` and 34 sub-TAC/balancing areas (`AVA`, `LADWP`, `BANC`, `MWD-TAC`, etc.).
  * `caiso_PRC_INTVL_LMP_RTM_*.csv` (19 files, 18.25 MB, **105,984 rows**): 5-minute Real-Time Market nodal prices (`LMP`, `MCC`, `MCE`, `MCL`) at `TH_SP15_GEN-APND`.
* **Columns:**
  * `SLD_FCST` (14): `INTERVALSTARTTIME_GMT`, `INTERVALENDTIME_GMT`, `LOAD_TYPE`, `OPR_DT`, `OPR_HR`, `OPR_INTERVAL`, `MARKET_RUN_ID`, `TAC_AREA_NAME`, `LABEL`, `XML_DATA_ITEM`, `POS`, `MW`, `EXECUTION_TYPE`, `GROUP`
  * `PRC_INTVL_LMP` (16): `INTERVALSTARTTIME_GMT`, `INTERVALENDTIME_GMT`, `OPR_DT`, `OPR_HR`, `NODE_ID_XML`, `NODE_ID`, `NODE`, `MARKET_RUN_ID`, `LMP_TYPE`, `XML_DATA_ITEM`, `PNODE_RESMRID`, `GRP_TYPE`, `POS`, `MW`, `OPR_INTERVAL`, `GROUP`
* **Date Range & Sampling Frequency:** `2024-06-01T00:00:00-00:00` to `2024-08-31T23:55:00-00:00` (`SLD_FCST` **1-hour**, `PRC_INTVL_LMP` **5-minute**).
* **Data Quality:** `0` missing/NaN/Inf cells; `0` exact duplicate rows.

#### 1.3 HAI 21.03 (HIL-based Augmented ICS Security Dataset)
* **Files:** `test1.csv` (43,201 rows), `test2.csv` (118,801 rows), `test3.csv` (108,001 rows), `test4.csv` (39,601 rows), `test5.csv` (92,401 rows) — **402,005 total records** (209.57 MB).
* **Columns (84 total):** `time`, **79 physical sensor/actuator tags** across boiler (`P1_*`), turbine (`P2_*`), water treatment (`P3_*`), and HIL simulator (`P4_*`), plus **4 label columns** (`attack`, `attack_P1`, `attack_P2`, `attack_P3`).
* **Date Range & Sampling Frequency:** `2020-07-07 15:00:00` to `2020-07-31 12:30:00` (5 non-contiguous capture windows); **1 Hz (1-second)** sampling.
* **Label Breakdown:**
  * Overall: **393,058 Normal (97.77%)** | **8,947 Attack (2.23%)**
  * Per file: `test1` = 629 (1.46%; P1=480, P2=149, P3=0); `test2` = 3,449 (2.90%; P1=2,414, P2=643, P3=238); `test3` = 1,535 (1.42%; P1=1,337, P2=372, P3=0); `test4` = 1,157 (2.92%; P1=1,035, P2=175, P3=360); `test5` = 2,177 (2.36%; P1=1,771, P2=525, P3=360).
* **Data Quality:** `0` missing/NaN/Inf cells; `0` exact duplicate rows.
* **Note on HAI `train1`–`train3`:** Official HAI `train1..3.csv.gz` (pure normal operation) were not downloaded by `preprocessing/download_hai.sh`, which targets `test1..5.csv` for supervised classification.

#### 1.4 IEEE 14-Bus Power Flow Test Case
* **Content:** Standard MATPOWER v2 struct (`mpc.baseMVA = 100`, `mpc.bus` [14×13], `mpc.gen` [5×21], `mpc.branch` [20×13], `mpc.gencost` [5×7], `mpc.bus_name`).
* **Composition:** 14 buses (1 slack, 4 PV generators, 9 PQ load buses; 11 loads totaling 259.0 MW / 73.5 MVAr), 20 branches (including 3 tap-changing transformers).
* **Note:** Thermal branch limits (`rateA`/`rateB`/`rateC`) are `0` (unbounded) in the raw UW CDF conversion; realistic MVA limits must be assigned if performing N-1 thermal overload studies.
* **Missing/Duplicate/Labels:** Static network model (no missing/duplicate rows, no attack labels).

---

## 2. Pending Datasets

| # | Dataset | Status | Blocking Reason | Exact Resolution Instructions |
|---|---|---|---|---|
| 3 | **PJM** (`inst_load`, `hrl_load_metered`, `rt_hrl_lmps`, `rt_fivemin_hrl_lmps`) | **Pending (0 files)** | PJM Data Miner 2 (`https://api.pjm.com/api/v1/...`) rejects anonymous requests (`HTTP 401`) and requires a free registered API subscription key (`Ocp-Apim-Subscription-Key`). Redistribution of raw PJM data requires a PJM license; internal research use is permitted. | 1. Register/log in at `https://apiportal.pjm.com/`.<br>2. Subscribe to **Data Miner 2** and copy your primary subscription key.<br>3. Run:<br>`PJM_API_KEY="YOUR_KEY" python3 -s preprocessing/download_iso.py --start 2024-06-01 --end 2024-08-31 --isos pjm`<br>*(Use `--start 2024-01-01 --end 2024-12-31` across all 3 ISOs if you want a full-year corpus.)* |

**Optional Companion Files Recommended (Same Sources, Keyless):**
* **NYISO Real-Time LBMPs** (`realtime` zonal CSVs from `mis.nyiso.com`) so NYISO, CAISO, and PJM all share **both Load and LMP** features on a common schema.
* **HAI 21.03 `train1.csv.gz`–`train3.csv.gz`** (from `icsdataset/hai`) if training unsupervised/semi-supervised anomaly detectors (autoencoders) purely on normal ICS operation.

---

## 3. Dataset Suitability Audit (Journal Criteria)

Evaluating whether the 5 datasets (`NYISO`, `CAISO`, `PJM`, `HAI 21.03`, `IEEE 14-Bus`) support a journal paper on *"Federated Learning-Based Cyberattack Detection and Resilient Smart Grid Security Using Digital Twin Technology"*:

| Requirement | Status | Detailed Assessment |
|---|---|---|
| **1. FL across 3 independent ISO clients** | **Partial (2/3 ready)** | NYISO & CAISO are ready; PJM awaits API key. Currently NYISO has `pal`+`rtfuelmix` while CAISO has `SLD_FCST`+`PRC_INTVL_LMP`. All 3 must be aligned to an identical feature schema (e.g., hourly zonal/total load + LMP + temporal features) for cross-ISO FedAvg. |
| **2. Real-world non-IID grid evaluation** | **Strong** | NYISO (11 zones, nuclear/hydro/gas), CAISO (35 TACs, solar duck curve, negative congestion prices), and PJM (13-state RTO) are genuinely non-IID. HAI `test1..5` split by capture file is also non-IID (`test1`/`test3` have zero `P3` attacks). |
| **3. Cyberattack detection** | **Supported (via HAI 21.03)** | Only **HAI 21.03** contains real ground-truth cyberattack labels (`8,947` attack records across 50 physical/cyber scenarios). ISO datasets have **no attack labels** and must not be represented as containing native cyberattacks. |
| **4. FDIA evaluation (clearly identified synthetic scenarios)** | **Supported (needs IEEE 14-Bus wiring)** | `case14.m` enables physics-valid stealthy FDIA ($z = Hx + e$, attack vector $a = Hc$ passing $\chi^2$ bad-data detection) driven by real NYISO/CAISO/PJM load trajectories. Currently `preprocess_iso.py` only injects statistical load/dispersion perturbations; upgrading to `case14.m` state-estimation FDIA makes this journal-grade. |
| **5. Replay & sensor manipulation robustness** | **Supported** | Directly testable via Replay/Freeze, Scaling, Ramp-bias, and bounded FGSM/PGD evasion on both HAI 21.03 continuous sensors and IEEE-14/ISO telemetry. |
| **6. Byzantine-robust FL** | **Supported by data, missing in code** | `server/server.py` currently uses vanilla `FedAvg`. Moreover, **Krum** ($n \ge 2f+3$) requires at least **5 clients** for $f=1$ attacker; with 3 ISO clients, either partition each ISO into regional zones (e.g., 6–9 utility clients) or use **Coordinate-wise Median / Trimmed Mean / Cosine-Filter** ($f < n/2$). |
| **7. Differential Privacy (DP) evaluation** | **Supported by data, missing in code** | Datasets support DP-SGD / Gaussian update perturbation + Membership Inference Attack (MIA) evaluation, but neither DP noise/clipping nor MIA auditing is implemented yet. |
| **8. Digital Twin validation** | **Gap in code** | `digital_twin/simulator.py` currently loads `centralized_baseline.pt` (not the FL global model), samples from `full_processed.csv` (leaking training rows), and uses constant `SEED=42` on every call (repeating identical flows on every tick). Also, `case14.m` is not yet coupled to the Digital Twin / ARA for physical grid state & contingency validation. |
| **9. Cross-client generalization** | **Supported** | Leave-One-ISO-Out (train on 2 ISOs, evaluate on 3rd) and Leave-One-File-Out on HAI 21.03 are directly supported once feature schemas match. |
| **10. Security & performance evaluation** | **Gap in code** | Current scripts only report accuracy/weighted F1/precision/recall. Missing: PR-AUC, ROC-AUC, FPR / false alarms per day, Time-to-Detect (TTD), Attack Success Rate (ASR) under poisoning/evasion, MIA AUC, ARA Self-DoS rate, and communication/inference latency. |

---

## 4. Research Gaps & Missing Requirements

### A. Additional Datasets (Minimal & Justified Only)
Do **not** add generic IT network datasets (e.g., NSL-KDD, CIC-IDS-2017) unless specifically targeting IT packet intrusion; they dilute the cyber-physical smart-grid focus.

1. **Required (Pending):** **PJM Data Miner 2** (`hrl_load_metered`, `rt_hrl_lmps`) — needed to complete the 3-ISO federated setup.
2. **Recommended (Same Sources, No New Registrations):**
   * **NYISO Real-Time LBMP (`realtime`)** — gives NYISO, CAISO, and PJM symmetric **Load + LMP** feature columns.
   * **HAI 21.03 `train1..3.csv.gz`** — provides pure-normal training runs for unsupervised/semi-supervised anomaly baselines without leaking attack distributions.
3. **Optional (Only if Reviewers Request Substation Protocol / PMU Layer):**
   * **ORNL / Mississippi State Power System Attack Dataset** (synchrophasor PMU + relay logs with labeled FDI/relay-trip attacks) — only needed if reviewers ask for multi-bus PMU cyber-event traces beyond `case14.m` synthetic FDIA and HAI process telemetry.

### B. Methodological & Codebase Gaps Found in Current Repo
1. **Temporal & Scaler Data Leakage:**
   * `preprocessing/preprocess_hai.py` fits `StandardScaler` on pooled `test1..5` *before* train/test splitting and splits 1 Hz time-series **randomly** (`train_test_split`), causing consecutive-second leakage across train/test and violating FL data-locality.
2. **FL Model Persistence & DT Integration:**
   * `server/server.py` never saves `fl_global.pt`; `digital_twin/simulator.py` tests `centralized_baseline.pt` instead.
3. **No Adversarial / Byzantine Defenses:**
   * No poisoning attacks (label-flipping, weight scaling) or robust aggregators (`Median`, `TrimmedMean`, `Cosine-Filter`, `Multi-Krum`).
4. **Unverified Privacy Claims:**
   * `README.md` notes gradient-inversion/MIA is untested; no $(\varepsilon, \delta)$-DP mechanism and no Flower TLS/mTLS transport security.
5. **ARA Self-DoS Vulnerability:**
   * `ara/agent.py` isolates an entire substation on a **single** flagged flow (`>= 1`), enabling an attacker to induce a grid outage via a single false positive. Needs sliding-window hysteresis and tiered mitigation.
6. **Dashboard Schema Drift & Broken Environment:**
   * React UI (`dashboard/ui/src/`) and Streamlit (`dashboard/app.py`) expect legacy keys (`traffic_type`, `anomaly_score`, `GridSimulator`) that do not match `twin_events.json` or `digital_twin/simulator.py`.
   * System Python has broken namespace leftovers for `torch`/`pandas` in `~/.local/lib/python3.12`, and `requirements.txt` omits `fastapi`, `uvicorn`, and `pandapower`.

### C. Required Missing Baselines & Metrics
* **Baselines:** Centralized MLP, Centralized 1D-CNN/LSTM, Unsupervised Autoencoder / Isolation Forest, Vanilla `FedAvg`, `FedProx`, and Robust FL (`FedMedian`, `TrimmedMean`, `Cosine-Filtered FedAvg`).
* **Cybersecurity Metrics:** PR-AUC, ROC-AUC, Recall at fixed FPR (`1%` / `5%`), False Alarms per 24h, Time-to-Detect (TTD in seconds/intervals), Poisoning Attack Success Rate (ASR), Evasion Robustness (`ε_adv` vs. Recall), Membership Inference Attack (MIA) AUC, ARA False-Isolation Rate, and Edge Latency / Bytes-per-Round.

---

## 5. Recommended Final Experimental Methodology

Structure the paper around a **two-track, physics-coupled evaluation**:

1. **System & Threat Model:** Define assets (ISO/ICS telemetry, FL weights, substation breakers) and 3 explicit adversaries:
   * **A1 (Byzantine Insider):** Compromised ISO/substation client performing label-flipping or gradient/weight poisoning.
   * **A2 (Honest-but-Curious Server / Eavesdropper):** Runs Membership Inference / gradient leakage against shared model updates.
   * **A3 (Cyber-Physical Attacker):** Injects stealthy DC/AC FDIA ($a = Hc$ on IEEE 14-Bus), Replay, Scaling, or bounded evasion perturbations onto grid sensors.
2. **Track 1 — Cross-ISO Federated Grid Security (NYISO + CAISO + PJM + IEEE 14-Bus):**
   * Map real hourly Load + LMP trajectories from **NYISO, CAISO, and PJM** onto the **IEEE 14-Bus** loads (`mpc.bus(:, Pd)`), solve power flow (`pandapower`/`MATPOWER` model) to generate physically consistent normal measurements $z = h(x) + e$, and inject stealthy FDIA ($a = Hc$), Replay, and Scaling attacks on held-out chronological test windows.
   * Evaluate non-IID FL convergence across the 3 ISOs (and zone-level sub-clients for $n \ge 5$ Krum experiments), Leave-One-ISO-Out generalization, Byzantine resilience, and DP-vs-MIA tradeoffs.
3. **Track 2 — Real ICS Cyberattack Validation (HAI 21.03):**
   * Replace random row splitting in `preprocess_hai.py` with **chronological per-file train/val/test splits** and **per-client local scaling**.
   * Evaluate real-time Time-to-Detect (TTD), per-subsystem attribution (`P1`–`P3`), and Digital Twin + hysteresis-hardened ARA mitigation loop using the saved **FL global model** (`fl_global.pt`).
4. **Digital Twin + Hardened ARA Validation:**
   * Couple the Digital Twin anomaly detector with IEEE 14-Bus power-flow verification so ARA evaluates both **cyber risk persistence** (sliding-window $k$-of-$n$ hysteresis) and **physical grid safety** (avoiding Self-DoS/line overloads before tripping).

---

## 6. Prioritized Action Plan

| Priority | Action Item | Target Files / Tools | Outcome |
|---|---|---|---|
| **P0** | Set up clean `venv` (`torch`, `flwr`, `scikit-learn`, `pandas`, `numpy`, `pandapower`, `fastapi`, `uvicorn`) and update `requirements.txt` | `requirements.txt` | Reproducible runtime without broken `~/.local` packages |
| **P0** | Register free PJM key at `apiportal.pjm.com` and pull PJM + NYISO LBMP (`realtime`) + full-year (or 6–12 mo) ISO window | `preprocessing/download_iso.py` | Complete symmetric 3-ISO federated dataset |
| **P1** | Fix chronological split + local scaling in `preprocess_hai.py`; fix `SEED` bug, held-out sampling, and `fl_global.pt` loading in Digital Twin | `preprocessing/preprocess_hai.py`, `server/server.py`, `digital_twin/simulator.py` | Leakage-free, scientifically valid baseline & DT |
| **P1** | Build IEEE 14-Bus + ISO physics-valid FDIA generator ($a = Hc$) using `case14.m` | `preprocessing/preprocess_iso.py` (new FDIA module) | Journal-grade smart-grid FDIA benchmark |
| **P2** | Implement Byzantine poisoning attacks + robust aggregators (`Median`, `TrimmedMean`, `Cosine-Filter`, `Multi-Krum`) | `server/server.py`, `clients/base_client.py` | Core cybersecurity resilience results |
| **P2** | Implement client-side $(\varepsilon, \delta)$-DP + Membership Inference Attack (MIA) evaluator + Flower TLS | `clients/base_client.py`, `server/server.py` | Quantified privacy-utility-security curves |
| **P3** | Add 1D-CNN/LSTM, Autoencoder, XGBoost, `FedProx` baselines + hysteresis-hardened ARA + MITRE ATT&CK for ICS mapping | `models/`, `ara/agent.py` | Complete comparative & mitigation evaluation |
| **P3** | Regenerate journal figures (PR/ROC, poisoning, DP-MIA, TTD, ARA Self-DoS) & fix React dashboard schema | `scripts/generate_paper_figures.py`, `dashboard/` | Publication-ready figures & consistent live demo |
