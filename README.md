# SmartGrid Sentinel — Final Status (10-Client Architecture)

Every number below comes from an actual, reproducible run in this repo (`seed = 42`, chronological leakage-free splits).
Reproduce with:
```bash
python preprocessing/preprocess_hai.py
python preprocessing/preprocess_iso.py --train-attacks
bash run_full_experiment.sh
python scripts/run_journal_experiments.py
python scripts/generate_paper_figures.py
python scripts/generate_journal_figures.py
```

## 1. Centralized Baseline — `python train_baseline.py`

Chronological, leakage-free HAI 21.03 split (`279,900` train / `120,605` held-out test rows, `79` sensor features, binary Normal/Attack):

| Metric | Uniform Loss | Class-Weighted (`CrossEntropyLoss`) |
|---|---|---|
| Accuracy | 98.76% | 97.22% |
| Weighted F1 | 0.9850 | 0.9763 |
| Attack Recall | 35.88% | **66.22%** |
| Attack Precision | 89.41% | 35.71% |
| FPR | 0.08% | 2.20% |
| ROC-AUC / PR-AUC | 0.8895 / 0.5981 | 0.8807 / 0.5860 |

## 2. 10-Client Federated Learning — `python server/server.py` + 10 clients

Real Flower `FedAvg` over `10` rounds across **`10` non-IID substation clients** (`client_1`..`client_10`, `config.HAI_CLIENT_SEGMENTS`), each with chronological local splitting and local-only `StandardScaler`:

- **Round 10 weighted client evaluation (`results/fl_metrics.json`):** `98.01%` accuracy, `0.9770` weighted F1, `45.35%` attack recall, `0.43%` FPR, `0.5367` PR-AUC.
- **Global checkpoint on pooled held-out test (`fl_global.pt`):** `98.82%` accuracy, `0.9860` weighted F1, `89.09%` attack precision, `0.09%` FPR.
- **10-Client US ISO Track (`4` NYISO + `3` CAISO + `3` PJM):** `74.67%` 5-class accuracy (`74.50%` 1D-CNN FL, `0.6009` PR-AUC), plus `f=1` and `f=2` Byzantine resilience (`CosineFilter` and `Multi-Krum` reject 100% of `scale_poison` attackers) and `LayerNorm` $(\varepsilon, \delta)$-DP evaluation (`results/journal_experiments.json`).

## 3. 10-Substation Digital Twin — `python digital_twin/simulator.py`

Simulates **10 substations (`SUB-1`..`SUB-10`)** over `30` ticks (`15` flows/substation/tick = `150` flows/tick = `4,500` held-out flow events) coupled with the IEEE 14-Bus DC power flow & WLS state estimator (`digital_twin/ieee14_physics.py`). Calibrated at the 99th percentile on `5,000` disjoint Normal flows (`thr = 0.0792`), with injected attacks at ticks `10, 15, 20, 25`.

Output: `results/twin_events.json` (`4,500` events; `0.294 ms` per 150-flow tick).

## 4. Hysteresis-Hardened ARA — `python ara/agent.py`

Deterministic hysteresis-hardened state machine (`normal -> monitor -> isolated -> normal`) with MITRE ATT&CK for ICS mapping across all **10 substations (`SUB-1`..`SUB-10`)**:
- **Naive single-flow mode:** `25` isolations (`22` false = `88.00%` Self-DoS rate).
- **Hysteresis-hardened mode:** `6` isolations (`3` false = `50.00%` Self-DoS rate), `27` monitor alerts, `28` restorations (`61` total actions in `results/ara_actions.json`).

## Privacy Guarantee (Structural + Empirical DP)

| Shared across the network | Stays local to each client |
|---|---|
| NN weight tensors only (`29.90 KB` HAI / `14.04 KB` ISO per round) | Raw sensor readings & utility load series |
| Aggregated evaluation metrics | Per-client `train.csv` / `test.csv` & local scalers |

## Author
Tenisha Akhila B. — B.Tech AI & Data Science, Amrita Vishwa Vidyapeetham
