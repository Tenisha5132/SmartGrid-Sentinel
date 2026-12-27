# SmartGrid Sentinel: Full Project Audit

**Date:** 27 December 2026
**Audited version:** `main` at commit `a8d9037`
**Verdict:** The software works as a prototype. The results are **not ready for a paper or journal** until C1–C4 are fixed.

## 1. What was checked

| Check | Result |
|---|---|
| Python code for models, FL, preprocessing, digital twin, ARA, API and Streamlit app | Read |
| Centralized and FL metrics on HAI, recomputed from the saved models | Match the saved JSON |
| Experiments 2 (IEEE 14-bus) and 6 (ARA), rerun | Match the saved JSON |
| Experiment 1 FedAvg, rerun | Close, not identical: accuracy 74.91% vs 74.67% saved |
| Experiment 4 clean case, four aggregators, three new seeds | Rerun; see H1 |
| All 9 paper figures | Viewed. Those whose values I compared match the JSON |
| Dashboard API, all 7 endpoints | All return HTTP 200 |
| Python dependencies | No conflicts |
| Secrets in the pushed files | None found by pattern search |

**Not checked:** the React UI was not built or type-checked (`node_modules` is not installed). Its components, `download_iso.py` and the figure scripts were only searched or skimmed. Experiment 5, the attack cases of Experiment 4, Leave-One-ISO-Out, the 1D-CNN and autoencoder runs, and the live Flower run were not rerun. There was no dependency vulnerability scan.

## 2. Critical: these affect the validity of the results

### C1. The "held-out" set contains FL training rows
**Where:** `preprocessing/preprocess_hai.py`, `config/settings.py` (`HAI_CLIENT_SEGMENTS`)

The central test set is the last 30% of each *file*. FL clients are cut from *segments* of the same files, and each trains on the first 70% of its segment. The two overlap.

| File | Central test rows | Also used to train an FL client |
|---|---|---|
| test1 | 12,961 | 0 |
| test2 | 35,641 | 23,460 |
| test3 | 32,401 | 20,700 |
| test4 | 11,881 | 0 |
| test5 | 27,721 | 18,900 |
| **Total** | **120,605** | **63,060 (52.3%)** |

1,109 of the 2,188 attack rows overlap. This affects `fl_global_on_centralized_test` in Experiment 3 and the whole digital twin / ARA evaluation, which loads the FL model and samples this pool. The code comment "never contains training rows" is wrong for the FL model.

The overlap did not visibly inflate the score: FL recall is 31.5% on overlapping rows and 48.7% on clean rows. The evaluation is still invalid. The per-client scores in `fl_metrics.json` and the centralized baseline are not affected.

**Fix:** split each file into train, validation and test once, then divide only the training part among clients.

### C2. The FL model is tested with different scaling than it was trained with
**Where:** `preprocess_hai.py`, `digital_twin/simulator.py`

Each client trains on data scaled by its own local scaler. The digital twin and Experiment 3 give the same model data scaled by the global scaler. The same sensor reading therefore becomes a different input.

**Fix:** use one agreed scaler, or apply each client's scaler to its own test data.

### C3. Almost every "Normal" ISO test row is affected by an attack
**Where:** `preprocessing/preprocess_iso.py` (`inject_cyber_physical_attacks`)

Attacks are 10–22 hours apart, but the features use 24-hour rolling windows. Rows after an attack are labelled Normal while their features still contain it. **9,927 of 9,948 Normal test rows (99.8%)** have an attack inside their 24-hour window. This probably contributes to the high false positive rate and to FDIA recall of only about 10–20%.

**Fix:** space attacks more than 24 hours apart, or exclude or separately label the recovery rows.

### C4. Accuracy is at or below "always predict Normal" in most cases

| Evaluation | Model accuracy | Always "Normal" | Attack recall |
|---|---|---|---|
| HAI centralized, class-weighted | 97.22% | **98.19%** | 66.2% |
| HAI FL, clients' own test sets | 98.01% | 96.97% | 48.2% pooled |
| ISO centralized MLP | 76.90% | **77.00%** | 54.4% |
| ISO FedAvg | 74.67% | **77.00%** | 41.6% |

The ISO centralized 1D-CNN (78.11%) is the one ISO model slightly above the 77.00% line. Every federated ISO model is below it.

**Fix:** lead with attack recall, precision, F1, PR-AUC and false alarms per hour. Do not headline accuracy.

## 3. High

**H1. One seed only, and the clean-case differences are tiny.** With three new seeds and no attacker, PR-AUC was:

| Method | Range over 3 seeds |
|---|---|
| FedAvg | 0.478–0.495 |
| Trimmed mean | 0.479–0.492 |
| Cosine filter | 0.478–0.495 (identical to FedAvg) |
| Multi-Krum | 0.480–0.495 |

No method is better on clean data. The collapse of FedAvg under `scale_poison` is large (accuracy 7.15% with two attackers), but was not rerun with other seeds. Report mean ± std over at least 5 seeds.

**H2. Detection varies widely between clients, and the average hides it.** The final FL model catches **0 of 241** attack rows at client 9 and 4.6% at client 4, but 99.6% at client 6. Add a per-client table.

**H3. The ARA still makes too many false isolations.** Hysteresis reduced false isolations from 22 to 3, but 3 of the 6 remaining isolations are false (50%). SUB-9 ends the run wrongly isolated. SUB-1 was already falsely isolated when its real attack arrived at tick 10. Only 4 attacks were injected, which is too few to support a rate.

**H4. The alert threshold and the model disagree.** The threshold is a risk of 0.079, so 30 of the 60 flagged flows were classified *Normal* by the model. The ARA can isolate a substation, with a MITRE attack label, on a flow the model calls Normal.

**H5. The privacy claim is stronger than the evidence.**
- At σ=2.0 the reported ε is 8.84. The noise is calibrated to sensitivity C. Hiding any change in a client's update needs 2C, which gives ε of about 20.8. State the neighbouring definition used.
- PR-AUC falls from 0.504 to 0.346 at the weakest noise level, so useful privacy costs most of the detection ability.
- The σ=0 case also turns off clipping, so the effects of noise and clipping are mixed.
- The membership test compares early training rows with later test rows. AUC below 0.5 suggests time drift, not privacy.

**H6. The perfect IEEE 14-bus score is not convincing.** The ML detector scores 100% on 600 samples because normal data follows a simple load pattern and the attacks are random angle changes. Test smaller attacks, attacks that follow normal load patterns, and realistic load profiles.

**H7. `main` and `sceecs-fixes` disagree.** `sceecs-fixes` has 6 commits missing from `main`, including an episode-based split, a validation set, 5 seeds and paper artifacts. Its method is stronger. It uses 3 clients where `main` uses 10, and merging conflicts in `digital_twin/simulator.py`. Its code also needs `HAI_CLIENT_FILE_MAP`, which `main` has removed. Choose one version as the source for the paper.

## 4. Medium

| # | Problem | Fix |
|---|---|---|
| M1 | README is out of date: 3 clients, 98.01% / 80.38% / 99.02%, 18 ARA actions. Its commands start 3 clients but the server waits for 10, so it hangs | Rewrite from the current JSON |
| M2 | `experimental_validation_report.md` describes an older run and contains links to local paths | Replace or archive it |
| M3 | No automated tests, although `pytest` is a dependency | Test split overlap, aggregators, ARA transitions and the API |
| M4 | FL traffic has no TLS, client authentication or secure aggregation. It is bound to localhost, so this is safe only as a demo | Add them before any network use |
| M5 | The grid physics is not linked to the attacks. All flows in a tick share the same grid state, attacks never change it, and the ARA ignores it. The 1.8 pu limit is a chosen value | Connect them, or describe the twin as a replay simulator |
| M6 | `trimmed_mean` always trims 1 client, even with 2 attackers, so its f=2 collapse is an unfair comparison | Set the trim to f |
| M7 | CIC-IDS-2017 mode is broken for 10 clients: only A, B and C are written, and about 70% of the data is dropped. It also uses a random split | Fix it or remove the mode |
| M8 | `run_full_experiment.sh` skips preprocessing and the journal experiments. ISO training also needs `--train-attacks`, or the training data has only Normal rows | Add every step |
| M9 | `requirements.txt` has only minimum versions | Pin the tested versions |
| M10 | NYISO uses local time while CAISO and PJM use UTC, so the hour features mean different things | Convert all to one convention |
| M11 | Two MITRE mappings look wrong: Replay as T0858 (Change Operating Mode), and T0831 listed under Impair Process Control (it belongs to Impact) | Check against the current ATT&CK for ICS matrix |

## 5. Low

- The dashboard needs port 8000, which another app on this computer is using. `start_dashboard.sh` would fail to start the API, and the UI would call the other app.
- `/api/twin-events?limit=0` returns every event and negative values give wrong slices. Add a minimum of 1.
- "Online" on the node page only means the log is less than 24 hours old.
- `fig_dp_mia_tradeoff.png` cuts off the last two MIA points, which are below 45%.
- `fig_class_weighting.png` and `fig_twin_risk_timeline.png` have legends covering data.
- `case14.m` exists both in the main folder and in `dataset/ieee14/`.
- The baseline plots label the test set as "Val". There is no separate HAI validation set.
- `scaler.pkl` is a pickle file. Only load it from a source you trust.

## 6. What is good

- The saved HAI metrics match the saved models exactly.
- Time-ordered splits with a 300-row gap replace the old random split.
- Scalers are fitted on training data only.
- DP noise no longer corrupts BatchNorm, because that experiment now uses LayerNorm.
- The digital twin calibrates its threshold on rows separate from those it evaluates.
- Model files are loaded safely with `weights_only=True`.
- The API is read-only and limits which sites can call it.
- The stealthy FDIA result is mathematically sound: the classic detector catches it only at its 1% false-alarm rate.

## 7. Order of work

1. Decide between `main` and `sceecs-fixes` (H7).
2. Fix the HAI split and scaling (C1, C2), and add a validation set.
3. Fix the ISO attack spacing (C3).
4. Add tests that fail if training and test rows overlap (M3).
5. Rerun everything with 5 or more seeds and per-client tables (H1, H2).
6. Retune the alert threshold on validation data and test the ARA with many more attacks (H3, H4).
7. Correct the DP, IEEE 14-bus and accuracy claims (H5, H6, C4).
8. Regenerate the figures and rewrite the README (M1, M2).

Steps 2 and 3 change the data, so every current HAI federated, digital twin, ARA and ISO number must be regenerated after them.
