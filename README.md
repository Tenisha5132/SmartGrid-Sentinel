# SmartGrid Sentinel — Final Status

Every number below came from an actual run in this repo, not a placeholder.
Reproduce with: `bash preprocessing/download_hai.sh && python preprocessing/preprocess_hai.py`
then the commands in each section.

## 1. Centralized baseline — `python train_baseline.py`

Real HAI 21.03 data (402,005 rows, 79 sensor features, binary Normal/Attack).

**First run (no class weighting):** 98.72% accuracy, but only **48.63% attack
recall** — the model was mostly predicting the majority class.

**Fixed with class-weighted `CrossEntropyLoss`** (inverse-frequency weights,
computed automatically from the training label distribution):

| Metric | Before | After |
|---|---|---|
| Accuracy | 98.72% | 98.01% |
| Attack recall | 48.63% | **80.38%** |
| Attack precision | 89.05% | 53.54% |

This is the expected, honest precision/recall tradeoff of correcting class
imbalance — report both numbers, not just accuracy, in the paper.
`SmartGridModelWrapper.compute_class_weights()` in `models/nn_model.py`.

## 2. Federated learning — `python server/server.py` + 3 clients

Ran live: real FedAvg over 10 rounds, 3 clients, each on a genuinely
different HAI source file (non-IID by construction — see
`config.HAI_CLIENT_FILE_MAP`). Each client applies the received global
weights before continuing local training (verified via the round-trip
self-test in `models/nn_model.py`), so this is real federated averaging,
not independent retraining per round.

Final round (10): **99.02% weighted accuracy, 0.9898 weighted F1** across
clients, on their own held-out test sets. Class weighting is applied
per-client, computed from each client's own local label distribution.

Raw logs: `logs/server.log`, `logs/client_1.log`, `logs/client_2.log`, `logs/client_3.log`.
Full round history: `results/fl_metrics.json`.

## 3. Digital Twin — `python digital_twin/simulator.py`

**Found and fixed a real methodological problem while testing this
end-to-end.** The report's original dynamic threshold formula
(`mean(risk) + 0.3*std(risk)`, computed per-tick from just that tick's 45
samples) is a *relative* outlier measure, not a calibrated one — testing
showed it flagged 20-35% of flows on **every single tick**, including
ticks with zero injected attacks. That's not usable as an alerting signal.

**Fixed** by calibrating a fixed threshold from the 99th percentile of risk
scores on 5,000 real held-out Normal-class flows
(`DigitalTwin._calibrate_threshold()`). Result: normal ticks now flag 0-4
flows (mostly 0), and the three actually-injected attack ticks (10, 15, 25)
clearly stand out with 10-13 flagged flows each. The original per-tick
formula is still computed and saved (`relative_threshold_per_tick` in each
event) for comparison, but the calibrated threshold is what's used for
flagging and what the ARA acts on.

Output: `results/twin_events.json` (1,350 real inference events).

## 4. Autonomous Response Agent — `python ara/agent.py`

**Real, working code — not a stub.** A deterministic rule-based state
machine (`ara/agent.py`), scoped honestly: not an LLM agent, not a learned
policy — a simple, auditable rule set that closes the loop the original C4
diagram left conceptual:

- If any flow at a substation is flagged, and the substation is currently
  `normal` → transition to `isolated`, log the triggering risk/evidence.
- If a substation stays `isolated` for 3 consecutive clean ticks → restore
  to `normal`.

Run against the calibrated twin output: **18 total actions (9 isolations,
9 restorations)**, correctly triggered around all three injected-attack
ticks (10, 15, 25), plus a few real false-positive isolations consistent
with the model's actual false-positive rate — ends in a clean `normal`
state for all three substations. Output: `results/ara_actions.json`,
`logs/ara.log`.

Extending this to a learned policy or an LLM-reasoned response is genuine
future work — say so directly if asked, don't imply this is more than a
rule-based mitigation demo.

## 5. Still explicitly NOT built (future work, stated honestly)

- **Threat Intelligence Integration Agent + Database** — would require
  integrating a real external feed (e.g. MISP). Deliberately left as
  future work rather than half-built, per the scope discussion — the
  detection pipeline being solid mattered more than a shallow integration.
- **Gradient-inversion / membership-inference testing** on the FL weight
  updates — the privacy guarantee is structural (raw data never
  transmitted) but hasn't been adversarially verified.
- **Non-IID robustness beyond the current 3-file split** — the current
  split is real (different source files per client) but only 3 clients;
  a Dirichlet-based stress test across more clients would strengthen the
  federated learning claims further.

## Run order (full pipeline)

```bash
bash preprocessing/download_hai.sh
python preprocessing/preprocess_hai.py
python train_baseline.py
python server/server.py &            # then in 3 more terminals:
python clients/client1.py
python clients/client2.py
python clients/client3.py
python digital_twin/simulator.py
python ara/agent.py
streamlit run dashboard/app.py
```

## Privacy guarantee (structural)

| Shared across the network | Stays local to each client |
|---|---|
| NN weight tensors only | Raw sensor readings (P1–P4) |
| Aggregated accuracy/F1 metrics | Per-client train/test CSVs |

## Author
Tenisha Akhila B. — B.Tech AI & Data Science, Amrita Vishwa Vidyapeetham
