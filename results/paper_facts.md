# Paper facts

All values are copied or arithmetically derived from saved files; nothing is estimated. Source files are named in each section.

## a. Main test metrics and thresholds

Calibration: for the twin threshold, $T$ is the 99th percentile of the risk score $1-P(\mathrm{Normal})$ on validation Normal rows only. Argmax uses the 0.5 decision boundary for the binary softmax. For `local_only`, each client has its own validation-calibrated $T$; the reported $T$ is the mean of the three client thresholds.

| Method | Operating point | Threshold T | Attack precision | Attack recall | Attack F1 | PR-AUC |
|---|---|---|---|---|---|---|
| `centralized` | `argmax` | 0.5 (argmax) | 0.5392 ± 0.1015 | 0.6336 ± 0.0099 | 0.5785 ± 0.0624 | 0.6223 ± 0.0120 |
| `centralized` | `dt_threshold` | 0.499924 ± 0.102464 | 0.5325 ± 0.1626 | 0.6340 ± 0.0086 | 0.5686 ± 0.0974 | 0.6223 ± 0.0120 |
| `local_only` | `argmax` | 0.5 (argmax) | 0.1453 ± 0.0297 | 0.4903 ± 0.0394 | 0.2217 ± 0.0293 | 0.4335 ± 0.0217 |
| `local_only` | `dt_threshold` | 0.602481 ± 0.113793 (mean of client thresholds) | 0.2066 ± 0.1351 | 0.4906 ± 0.0418 | 0.2683 ± 0.0987 | 0.4335 ± 0.0217 |
| `fedavg_no_class_weights` | `argmax` | 0.5 (argmax) | 0.9147 ± 0.0393 | 0.4880 ± 0.0331 | 0.6350 ± 0.0205 | 0.6233 ± 0.0184 |
| `fedavg_no_class_weights` | `dt_threshold` | 0.001527 ± 0.000753 | 0.3670 ± 0.1989 | 0.6668 ± 0.0175 | 0.4471 ± 0.1556 | 0.6233 ± 0.0184 |
| `fedavg_class_weights` | `argmax` | 0.5 (argmax) | 0.8245 ± 0.0157 | 0.5746 ± 0.0205 | 0.6770 ± 0.0165 | 0.6225 ± 0.0079 |
| `fedavg_class_weights` | `dt_threshold` | 0.149422 ± 0.036483 | 0.4216 ± 0.1167 | 0.6581 ± 0.0070 | 0.5068 ± 0.0819 | 0.6225 ± 0.0079 |

Source: `results/sceecs_summary_mean_std.csv`, `results/sceecs_thresholds.csv`.

## b. Attack episodes, attack rows and Normal rows by client

The split is fixed, so these counts are identical for every seed (42, 1, 2, 3, 4).

| Seeds | Client | Split | Attack episodes | Attack rows | Normal rows |
|---|---|---|---|---|---|
| 42, 1, 2, 3, 4 | client_A | train | 15 | 2,738 | 94,463 |
| 42, 1, 2, 3, 4 | client_A | val | 4 | 603 | 31,798 |
| 42, 1, 2, 3, 4 | client_A | test | 6 | 737 | 31,663 |
| 42, 1, 2, 3, 4 | client_B | train | 2 | 553 | 64,248 |
| 42, 1, 2, 3, 4 | client_B | val | 4 | 617 | 20,983 |
| 42, 1, 2, 3, 4 | client_B | test | 2 | 365 | 21,235 |
| 42, 1, 2, 3, 4 | client_C | train | 11 | 2,319 | 76,882 |
| 42, 1, 2, 3, 4 | client_C | val | 3 | 371 | 26,030 |
| 42, 1, 2, 3, 4 | client_C | test | 3 | 644 | 25,756 |

Source: `results/sceecs_experiment_config.json` -> `split_metadata`.

## c. `local_only` evaluation and aggregation

`local_only` trains one model per client on that client's own training partition. Each model is evaluated on its own client test partition. The per-client predictions and risks are concatenated once, so the pooled evaluation covers the shared test set exactly once. Global metrics are computed from the concatenated arrays, not by averaging client metrics. Each client threshold is calibrated on that client's validation Normal rows.

| Seed | Client | Threshold T | Validation Normal rows |
|---|---|---|---|
| 42 | client_A | 0.401836 | 31,798 |
| 42 | client_B | 0.237098 | 20,983 |
| 42 | client_C | 0.700067 | 26,030 |
| 1 | client_A | 0.795477 | 31,798 |
| 1 | client_B | 0.543608 | 20,983 |
| 1 | client_C | 0.954290 | 26,030 |
| 2 | client_A | 0.559542 | 31,798 |
| 2 | client_B | 0.371523 | 20,983 |
| 2 | client_C | 0.938907 | 26,030 |
| 3 | client_A | 0.531004 | 31,798 |
| 3 | client_B | 0.273779 | 20,983 |
| 3 | client_C | 0.920916 | 26,030 |
| 4 | client_A | 0.451230 | 31,798 |
| 4 | client_B | 0.451312 | 20,983 |
| 4 | client_C | 0.906623 | 26,030 |

Source: `scripts/run_sceecs_revision.py` (evaluation code), `results/sceecs_thresholds.csv`.

## d. Class-weight exponent sweep

Selection split: `validation`; seeds 42, 1, 2. Rule: highest mean validation Attack F1 across seeds; ties broken by mean validation Attack recall.

| Exponent | Validation Attack precision | Validation Attack recall | Validation Attack F1 | Validation PR-AUC |
|---|---|---|---|---|
| 0.50 | 0.676176 ± 0.012307 | 0.346114 ± 0.003841 | 0.457804 ± 0.000984 | 0.365566 ± 0.012021 |
| 0.65 | 0.699798 ± 0.012741 | 0.364970 ± 0.018457 | 0.479430 ± 0.013923 | 0.371188 ± 0.014802 |
| 0.80 | 0.690189 ± 0.044082 | 0.369369 ± 0.005840 | 0.480915 ± 0.012254 | 0.367579 ± 0.009265 |
| 1.00 | 0.693243 ± 0.026697 | 0.366227 ± 0.010180 | 0.479185 ± 0.013200 | 0.366862 ± 0.006742 |

Chosen exponent: **0.80**.

Chosen setting, final test evaluation (mean ± std over seeds 42, 1, 2):

| Operating point | Attack precision | Attack recall | Attack F1 | PR-AUC | Threshold T |
|---|---|---|---|---|---|
| `argmax` | 0.799906 ± 0.012285 | 0.554410 ± 0.003189 | 0.654879 ± 0.004602 | 0.615783 ± 0.001670 | 0.5 (argmax) |
| `dt_threshold` | 0.422676 ± 0.053244 | 0.657121 ± 0.009451 | 0.512861 ± 0.035702 | 0.615783 ± 0.001670 | 0.083899 ± 0.025465 |

Source: `results/sceecs_class_weight_sweep_summary.csv`, `results/sceecs_class_weight_choice.json`, `results/sceecs_class_weight_test_summary.csv`.

## e. Per-client metrics for FedAvg class-weighted

**MISSING.** The current saved results do not contain per-client metrics for `fedavg_class_weights`. `results/sceecs_metrics_raw.json` has only global test metrics for that method. `results/sceecs_confusion_matrices.json` has per-client matrices only for `local_only`. `results/sceecs_per_client_metrics.csv` is from the old random split (timestamp 03:00) and is not valid for the episode-disjoint revision.

## f. ARA results

| Item | Value |
|---|---|
| Total actions | 17 |
| Isolations | 9 |
| Restorations | 8 |
| Isolations at true attack ticks [10, 15, 25] | 2 |
| Isolations elsewhere | 7 |
| Isolations matching true tick and substation | 2 |
| False-positive isolation rate | 7/9 = 77.78% |

False-positive isolation rate is defined here as isolation actions not at a true attack tick divided by all isolation actions. Tick 10 SUB-A was already isolated after the tick-8 alert, so no new tick-10 isolation action was counted; 2 of the 3 true attack pairs received a new isolation action.

Source: `results/ara_summary.json`, `results/ara_actions.json`.

## g. Model and training configuration

| Item | Value |
|---|---|
| Model | `SmartGridNN` |
| Input dimension | 79 features |
| Hidden layers | 64, 32 |
| Layer block | Linear -> BatchNorm1d -> ReLU -> Dropout |
| Dropout | 0.7 |
| Output | 2 logits (Normal, Attack) |
| Optimizer | Adam |
| Learning rate | 5e-3 |
| Weight decay | 1e-4 |
| Batch size | 512 |
| Loss | CrossEntropyLoss; class weights where applicable |
| A/B centralized epochs | 30 |
| A/B local-only epochs | 30 per client |
| A/B FedAvg | 10 rounds x 3 local epochs |
| Convergence run | 30 rounds x 3 local epochs, seeds 42,1,2 |
| Sweep | 10 rounds x 3 local epochs, seeds 42,1,2 |
| A/B seeds | 42, 1, 2, 3, 4 |
| Class-weight exponent | 1.0 in A/B and convergence; swept in D |

Source: `config/settings.py`, `models/nn_model.py`, `scripts/revision_common.py`, `results/sceecs_experiment_config.json`, `results/sceecs_convergence_fedavg_cw_summary.json`, `results/sceecs_class_weight_choice.json`.

## h. Dataset facts

| Item | Value |
|---|---|
| Dataset | HAI 21.03 test1..test5.csv |
| Total rows | 402,005 |
| Features | 79 |
| Total Attack rows | 8,947 |
| Overall Attack rate | 2.2256% |
| Total attack episodes | 50 |
| train rows / Attack rows / Attack rate | 241,203 / 5,610 / 2.3258% |
| val rows / Attack rows / Attack rate | 80,402 / 1,591 / 1.9788% |
| test rows / Attack rows / Attack rate | 80,400 / 1,746 / 2.1716% |
| client_A HAI files | test1.csv, test2.csv |
| client_B HAI files | test3.csv |
| client_C HAI files | test4.csv, test5.csv |

Source: `results/sceecs_experiment_config.json` -> `split_metadata`.
