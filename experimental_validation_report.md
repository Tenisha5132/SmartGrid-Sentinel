# Complete Experimental Validation Audit — SmartGrid Sentinel

**Audit Date:** 2026-12-27  
**Workspace:** `/home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main`  
**Audit Policy:** Strict read-only verification. No datasets were downloaded, deleted, renamed, or modified; no existing experimental results (`results/`, `logs/`, `models/`, `processed_data/`) were altered.

---

## Executive Verdict

**VERDICT: `MAJOR ISSUES FOUND`**

While the core infrastructure (chronological HAI splitting, IEEE 14-Bus DC WLS/FDIA physics engine, Flower FL transport, Multi-Krum defense against `scale_poison`, ARA hysteresis Self-DoS reduction, and deterministic `seed=42` execution) is real and reproducible, **five major experimental/methodological defects** currently block journal submission:
1. **Cross-ISO 5-class IDS exhibits `38.99%–56.97%` FPR (`46.03%–50.90%` MLP accuracy)** due to extreme inverse-frequency class weighting and an unextracted zero-variance feature (`subzone_dispersion = 0.0`) on PJM.
2. **Differential Privacy (`exp5_dp_and_mia`) collapses to `8.14%–9.33%` accuracy at $\sigma = 0.25\text{–}0.50$** because `apply_dp_noise()` injects Gaussian noise into `BatchNorm1d` running statistics (`running_mean` / `running_var`), breaking the privacy-utility curve.
3. **HAI 21.03 lacks attack-wise (`attack_P1`, `attack_P2`, `attack_P3`, 50-scenario) evaluation** because `preprocess_hai.py` discards subsystem attack labels.
4. **Published figure [fig_class_weighting.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_class_weighting.png) displays hardcoded legacy numbers** (`80.4%` recall / `53.5%` precision) that contradict the actual chronological results in `baseline_metrics.json` (`65.17%` / `38.10%`) and `journal_experiments.json` (`35.88%` / `89.41%` uniform), and two other figures ([fig_fl_convergence.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_fl_convergence.png), [fig_ara_timeline.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_ara_timeline.png)) have mislabeled titles/legends.
5. **ISO time-zone mismatch & single-hour gaps:** NYISO timestamps are US/Eastern local time (missing DST hour `2024-03-10 02:00`), whereas CAISO and PJM are UTC (`8,781` common hours vs `8,784` leap-year hours).

---

## 1. Verification of Core Integrity Checks

### 1.1 Output Files & NaN/Inf Audit
All five result JSON files exist, are valid JSON, and contain **0 `NaN` or `Inf` values**:
* [baseline_metrics.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/baseline_metrics.json) (`833 B`, 0 non-finite)
* [fl_metrics.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/fl_metrics.json) (`3,439 B`, 0 non-finite)
* [twin_events.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/twin_events.json) (`531,070 B`, `1,350` events, 0 non-finite)
* [ara_actions.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/ara_actions.json) (`6,496 B`, `15` actions, 0 non-finite)
* [journal_experiments.json](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/journal_experiments.json) (`20,765 B`, 0 non-finite)

### 1.2 Train / Validation / Test Leakage Audit
* **ISO Splits (`processed_data/iso/`):** Verified strictly chronological (`train_max < val_min < test_min`) with `0` timestamp overlaps and `0` NaNs across `nyiso`, `caiso`, and `pjm`. Train mean $\approx 0.0$ (`max |mean| = 0.0`), confirming local-only scaling fit strictly on each client's `train.csv`.
* **HAI Splits (`processed_data/`):** Verified `centralized_split.npz` (`279,900` train / `120,605` test) has `0` non-finite entries, `0` exact row overlaps in the first `10,000` test rows against `X_train`, and `heldout_test.csv` matches `X_test` exactly (`np.allclose(..., atol=1e-6) == True`).
* **Minor Leakage Found — Digital Twin Threshold Calibration:** In [simulator.py](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/digital_twin/simulator.py), `_calibrate_threshold()` samples `5,000` Normal rows from `heldout_test.csv` (`p99 = 0.3550`), and `run()` subsequently samples its `1,350` evaluation flows from the **same** `heldout_test.csv` pool. Calibration should use a separate validation slice.

### 1.3 Random Seed Reproducibility Test
Executed two independent runs with `set_global_seed(42)` on `client_nyiso` (3 epochs) and `IEEE14PhysicsEngine` (`load_scale=1.05`):
* **PyTorch ML:** Run 1 == Run 2 **bit-for-bit** (`Acc=0.493`, `F1=0.5565`, `AtkRec=0.7631`, `PR-AUC=0.565`, `ROC-AUC=0.7431`).
* **IEEE 14-Bus Physics:** Run 1 == Run 2 **bit-for-bit** (`r_norm = 0.01902426`, `r_fdia = 0.01902426`, `BDD_norm = False`, `BDD_fdia = False`).

### 1.4 8,783 Hourly Observations & Missing PJM Demand Audit
* **2024 Leap Year Expected Hours:** `8,784` (`366 × 24`).
* **Observed Counts:** `nyiso = 8,783`, `caiso = 8,783`, `pjm = 8,783`; exact 3-ISO timestamp intersection = **`8,781` hours**.
* **Missing Hours Identified:**
  * `nyiso` misses `2024-03-10 02:00:00` (US/Eastern DST spring-forward gap — proving `nyiso_pal` timestamps are local Eastern Time, whereas `caiso` and `PJM.xlsx` are UTC).
  * `caiso` misses `2024-08-31 17:00:00` (UTC).
  * `pjm` misses `2024-11-04 05:00:00` (UTC).
* **Impact of Missing PJM Demand:** In `PJM.xlsx`, `47` hours in 2024 lacked raw `Demand`; `46` were filled via `Imputed demand` inside `_load_pjm_eia930_xlsx`, leaving only `1` missing hour (`2024-11-04 05:00:00`). However, because `preprocess_iso.py` did not parse `PJM.xlsx`'s 20 `Subregion *` columns, `client_pjm` has **`subzone_dispersion = 0.0` constantly** (verified by `train_scaled_std_err_max = 1.0` in `client_pjm`), creating an artificial constant-feature discrepancy relative to NYISO and CAISO.

---

## 2. Experiment-by-Experiment Validation

### Experiment 1: Cross-ISO Federated Learning (`NYISO`, `CAISO`, `PJM`)
* **Verified:** Client separation, strict local scaling, non-IID distributions, `FedAvg`, `FedProx`, `Median`, `TrimmedMean`, `CosineFilter`, and Leave-One-ISO-Out (LOIO) all executed and reported Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC.
* **Issues Found:**
  1. **Unacceptable False Positive Rate (`38.99%–56.97%` FPR; `78.35%` LOIO-NYISO):** Full inverse-frequency class weights (`~18x` on minority attack classes) over-predict attacks, leaving 5-class MLP accuracy at `46.03%–50.90%` (`1D-CNN: 60.56%`).
  2. **Unfair Epoch Budget & Architecture Gap:** Centralized baselines trained for `15` epochs (`lr=3e-3`), whereas FL models ran `10 rounds × 5 local epochs = 50` local passes; `1D-CNN` was not evaluated under FL.
  3. **Redundant Strategies for $n = 3$:** `Median` and `TrimmedMean` (`trim_beta=1`) are mathematically identical when $n = 3$ (`Acc = 0.5090` for both), and `CosineFilter` rejected 0 clients among 3 clean clients (`Acc = 0.5023`, identical to `FedAvg`).

### Experiment 2: IEEE 14-Bus Stealthy FDIA vs. $\chi^2$ BDD
* **Verified:** Across `500` trials (`34` measurements, `13` states, `21` dof, `bdd_threshold_p99 = 0.031198`), stealthy FDIA ($a = Hc$) produced **exact identical residuals** (`0.022808` vs `0.022808`) and **identical trigger rate (`1.20%`)** to clean noise, whereas unstructured perturbations triggered `100.00%` BDD detection (`mean residual = 0.364028`).
* **Limitation:** Pure DC physics benchmark; ML detection of $a = Hc$ directly on `case14.m` SCADA vectors ($34$-dim) was not separately evaluated (the ML FDIA class in Exp 1 uses 14 ISO load-telemetry features, not 34 SCADA bus/branch measurements).

### Experiment 3: HAI 21.03 Cyberattack Detection
* **Verified:** Supervised Uniform MLP (`98.76%` Acc / `35.88%` AtkRec / `89.41%` AtkPrec / `0.5981` PR-AUC), Class-Weighted MLP (`97.45%` / `65.17%` / `38.10%` / `0.5829`), Class-Weighted 1D-CNN (`95.45%` / `62.39%` / `22.62%` / `0.4894`), Unsupervised Autoencoder trained on `120,000` pure-normal rows (`98.17%` / `55.35%` / `1.04%` FPR / `0.5062` PR-AUC), and 10-round FL `cosine_filter` (`98.68%` Acc / `51.08%` AtkRec / `0.51%` FPR / `0.5260` PR-AUC).
* **Issues Found:**
  1. **No Attack-Wise Evaluation:** `attack_P1`, `attack_P2`, `attack_P3` (Boiler, Turbine, Water Treatment) and the 50 HAI attack scenarios are collapsed into binary `attack_class` (`0/1`), so per-subsystem recall and Time-to-Detect (TTD) are missing.
  2. **Evaluation Scaling Mismatch:** `fl_metrics.json` evaluates on locally-scaled `client_A/B/C` test sets (and omits `attack_precision` / confusion matrix), whereas centralized baselines evaluate on globally-scaled `centralized_split.npz`.

### Experiment 4: Byzantine Resilience (`6` ISO Sub-Clients, `1` Compromised)
* **Verified:** `FedAvg` catastrophically fails under `scale_poison` (`Acc = 5.28%`, `FPR = 100%`, `PR-AUC = 0.2275`), while `Multi-Krum` maintains `Acc = 54.51%`, `AtkRec = 71.49%`, `PR-AUC = 0.4595` (rejecting 1 update/round, `rej=8`), and `Median` / `TrimmedMean` maintain `PR-AUC = 0.3980 / 0.3809`.
* **Issues Found:**
  1. **Over-Rejection on Clean Data:** `CosineFilter` rejected `13` legitimate non-IID updates under `atk = none` (dropping clean `PR-AUC` from `0.4877` to `0.4605`), and `Multi-Krum` always drops `f = 1` client/round (`rej=8`) even when `0` attackers exist.
  2. **`label_flip` Metric Distortion:** `FedAvg` (`64.61%`) and `CosineFilter` (`68.52%`) show *higher* accuracy under `label_flip` than Clean (`51.88%`) only because label flipping counteracts inverse-frequency bias while collapsing Attack Recall (`49.55%` / `39.93%`).
  3. **Single-Track Scope:** Tested only on 6-subclient ISO data, not on HAI 21.03.

### Experiment 5: Differential Privacy & Membership Inference
* **Verified Code Execution:** Executed $\sigma \in \{0.0, 0.25, 0.5, 1.0, 2.0\}$ with `clip_norm = 0.1`, `rounds = 10`, $\delta = 10^{-5}$.
* **Major Defect Found — Utility Collapse & BatchNorm Corruption:**
  * Accuracy drops from `50.23%` ($\sigma=0$) to **`8.14%`** ($\sigma=0.25$, $\varepsilon=171.51$) and **`9.33%`** ($\sigma=0.5$, $\varepsilon=51.51$), then rebounds artificially to **`48.48%`** at $\sigma=2.0$ ($\varepsilon=8.84$) while `PR-AUC` drops monotonically to `0.2745` and `AtkRec` drops to `52.15%`.
  * **Root Cause:** `apply_dp_noise()` in `clients/base_client.py` adds Gaussian noise to **all** floating-point `state_dict()` tensors, including `BatchNorm1d.running_mean` and `running_var`. Corrupting BatchNorm statistics destroys inference calibration even at weak privacy budgets ($\varepsilon = 171.5$).
  * **Privacy Accounting & MIA Limitations:** `compute_dp_epsilon()` omits Poisson subsampling amplification (`q = batch_size / N`), and baseline MIA ROC-AUC is already near random (`0.5411` at $\sigma=0$) using a simple single-loss threshold without shadow models.

### Experiment 6: ARA Self-DoS Ablation & Overhead
* **Verified:** Reproducible reduction of false isolations from `4/6` (`66.67%` Self-DoS rate, ending with `SUB-C` stuck `isolated`) in Naive mode to `0/3` (`0.00%` Self-DoS rate, all substations restored cleanly to `normal`) in Hysteresis-Hardened mode, with `0.108 ms` DT tick inference latency and `29.90 KB` (HAI) / `14.04 KB` (ISO) per-client-round payload.
* **Limitation:** Evaluated on a single 30-tick trace (`1,350` flows, only `3` injected attack ticks).

---

## 3. Consistency Check: JSONs, Summary Tables, and Figures

* **[journal_results_summary.md](file:///home/jagapathi/.gemini/antigravity/brain/b954212d-9838-4ac9-8922-92cb3ecfdb4b/journal_results_summary.md):** All numbers match `journal_experiments.json`, `baseline_metrics.json`, `fl_metrics.json`, `twin_events.json`, and `ara_actions.json` accurately.
* **Figures Requiring Correction in `results/figures/`:**
  1. [fig_class_weighting.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_class_weighting.png): Uses hardcoded legacy random-split values (`98.7% / 48.6% / 89.0%` vs `98.0% / 80.4% / 53.5%`) instead of the actual chronological `baseline_metrics.json` / `journal_experiments.json` values (`98.76% / 35.88% / 89.41%` vs `97.45% / 65.17% / 38.10%`), and the legend overlaps the `89.0` label.
  2. [fig_fl_convergence.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_fl_convergence.png): Title states `"FedAvg, 3 real clients"` even though `results/fl_metrics.json` was run with `cosine_filter`.
  3. [fig_ara_timeline.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_ara_timeline.png): Plots `monitor` state transitions (`ticks 7, 9, 23, 29`) as green `"Restored"` circles alongside true `normal` restorations.
  4. [README.md](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/README.md): Still cites pre-chronological baseline numbers (`98.72% / 48.63%`, `98.01% / 80.38%`), legacy FL round 10 (`99.02%`), and legacy ARA (`18 actions: 9 isolations, 9 restorations`).

---

## 4. List of Methodological Issues

1. **DP noise injected into `BatchNorm1d` running buffers** (`clients/base_client.py`), causing severe model collapse (`8.14%` accuracy) at $\sigma = 0.25$.
2. **Unbounded inverse-frequency class weights on 5-class ISO data** causing `39%–57%` normal false positive rates.
3. **Constant `subzone_dispersion = 0.0` for `client_pjm`** because `PJM.xlsx`'s 20 `Subregion *` columns are not extracted.
4. **Time-zone mismatch** (NYISO US/Eastern local vs CAISO/PJM UTC) and `8,781` vs `8,783` timestamp misalignment across 2024.
5. **Digital Twin calibration leakage:** `p99` threshold calibrated on `5,000` Normal rows drawn from the same `heldout_test.csv` file used for evaluation.
6. **Centralized vs. FL training budget mismatch on ISO** (`15` centralized epochs vs `50` total local epochs in FL) and **scaling mismatch on HAI** (global scaler vs local client scalers).
7. **`CosineFilter` clean-round over-rejection** (`13` rejections under `atk=none` due to `cosine_threshold=0.25` under non-IID sub-clients).

---

## 5. List of Missing Experiments

1. **HAI 21.03 Subsystem & Attack-Wise Evaluation:** Per-subsystem (`attack_P1`, `attack_P2`, `attack_P3`) recall, scenario-wise detection rate across all 50 HAI attack windows, and Time-to-Detect (TTD in seconds).
2. **IEEE 14-Bus ML FDIA Detection:** Evaluating ML/FL detectors directly on `34`-measurement IEEE 14-Bus SCADA vectors ($z = Hx + e + Hc$) rather than only on 14 ISO load features.
3. **1D-CNN under Federated Learning:** `SmartGrid1DCNN` was tested centrally on ISO and HAI, but not under `FedAvg` / `FedProx` / `Multi-Krum`.
4. **Byzantine Resilience on Real ICS Data (HAI 21.03):** Currently tested only on 6-subclient synthetic ISO attacks.
5. **Fixed-FPR Threshold Evaluation (`1%` / `5%` FPR) & False Alarms per 24h:** Important for operational grid IDS comparisons.
6. **Calibrated DP Privacy-Utility Curve:** Re-running DP after replacing `BatchNorm` with `LayerNorm`/`GroupNorm` or excluding running stats from DP noise, plus stronger shadow-model MIA or gradient-inversion testing.

---

## 6. List of Results & Artifacts Requiring Correction

1. **Re-generate `exp5_dp_and_mia`** after fixing `apply_dp_noise()` to exclude `BatchNorm` buffers (`running_mean`, `running_var`, `num_batches_tracked`) or switching to `GroupNorm`/`LayerNorm`.
2. **Re-tune `exp1_cross_iso` and `exp4_byzantine_resilience`** using dampened class weights (e.g., $\sqrt{N / (K \cdot n_c)}$) and equalized total optimization steps, plus extracting PJM's 20 `Subregion *` columns so `subzone_dispersion` is non-zero.
3. **Regenerate [fig_class_weighting.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_class_weighting.png)** from actual `baseline_metrics.json` & `journal_experiments.json` values (`98.76% / 35.88% / 89.41%` vs `97.45% / 65.17% / 38.10%`) and fix legend placement.
4. **Fix [fig_fl_convergence.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_fl_convergence.png)** title (`cosine_filter`, not `FedAvg`) and **[fig_ara_timeline.png](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/results/figures/fig_ara_timeline.png)** to distinguish `monitor` from `restored` (`normal`).
5. **Update [README.md](file:///home/jagapathi/Pictures/sem6/sem6/projects/SmartGrid-Sentinel-main/README.md)** to reflect the current chronological HAI baseline (`97.45%`), FL Round 10 (`98.68%`), and hardened ARA (`15` actions, `3` isolations, `0` false isolations) numbers.

---

## 7. Final Recommendation on Journal Submission Readiness

**Current Status:** **`MAJOR ISSUES FOUND`** — **Do not submit to a journal with the current Cross-ISO, DP, and hardcoded figure numbers as-is.**

To reach **`READY FOR MANUSCRIPT`**:
1. Fix `apply_dp_noise()` (exclude BatchNorm running statistics) and re-run `exp5_dp_and_mia` so the DP utility curve is physically meaningful.
2. Dampen 5-class ISO weights (and extract PJM's 20 subregions) so Cross-ISO FPR drops from `50%` to a publishable operational range while preserving attack recall.
3. Add HAI 21.03 subsystem-wise (`P1`/`P2`/`P3`) + Time-to-Detect evaluation and separate Digital Twin calibration from evaluation rows.
4. Regenerate `fig_class_weighting.png`, `fig_fl_convergence.png`, `fig_ara_timeline.png`, and `README.md` directly from the verified JSONs.
