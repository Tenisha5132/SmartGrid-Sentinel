# CertGrid: a safe agent framework for a hacked power grid

Code, tests, experiments and figures for the paper draft "certified agentic defense".
Agents find an attack, contain it and bring the power back. None of them is trusted: every step they propose goes
through a signed message broker and a certified gate. The gate releases a step only if no grid state that fits the
trustworthy readings turns harmful after it, whichever sites are lying.

![framework](results/figures/1_framework.png)

## Run it

    pip install -r requirements.txt        # Python 3.11
    python run.py demo                     # one attack, step by step (needs data and limits for copy 0)
    python run.py quick                    # the whole path with two cases per experiment, into results_quick/
    python run.py all                      # everything in the paper

`all` runs seven steps: `data`, `limits`, `tests`, `demo`, `experiments`, `figures`, `compare`. Each can be run alone.
Finished files are skipped, so a stopped run carries on where it left off. To force a rerun, delete the file in `results/`.
Times on four cores: `quick` about 15 minutes, `all` about two hours, `demo` under a minute once data and limits exist. The limits are
already in `cache/`, so they are only measured again if you delete that folder (about 30 minutes). The data takes 1.3 GB on disk.

The data step downloads 2024 load files from the public NYISO site (mis.nyiso.com). If you already have the zip files, use `--nyiso DIR`.

## What is where

| Folder | Holds |
|---|---|
| `certgrid/` | the framework: `gate.py` (the certified gate), `broker.py` (signed messages), `agents.py` and `containment.py` (Watcher, Defender, Healer, Investigator), `acgrid.py`, `grid.py`, `physics.py` (power flow), `federated.py` (detector), `base_style.py` (our version of the base paper's checks) |
| `dataset/` | builds the 39-bus and 89-bus datasets, checks them, and runs simple baselines |
| `experiments/` | one file per experiment |
| `figures/` | draws every figure from the result files |
| `tests/` | 18 tests of the gate and the broker |
| `results/` | result files, `summary.json`, `demo.json` and `figures/` (PDF for the paper, PNG at 300 dpi) |
| `results_llm/` | results of the language model test |
| `cache/` | the gate's measured error limits, so they need not be measured again |
| `config.json` | number of cases per experiment and dataset copy |
| `paper_numbers.json` | the numbers in draft 2; `compare` checks a run against them |

## Experiments

| File | Question it answers |
|---|---|
| `hijacked_recovery` | can a hijacked agent and one lying site get a harmful recovery step released? |
| `supplier_groups` | the same when all sites of one supplier lie together |
| `hijacked_defender` | the same for the agent that opens lines |
| `combined_campaign` | poisoned detector, lying sites, hijacked agent and forged confirmation at once |
| `whole_loop` | the full recovery under attack, with and without message checks |
| `prompt_injection` | can instructions hidden in a log turn a language model agent? |
| `poisoned_detector` | how far poisoning lowers the federated detector |
| `honest_recovery`, `line_opening`, `smaller_errors` | what safety costs when nobody lies, and why |
| `confirm_sites` | how many sites the operator must confirm to unlock a step |
| `broken_assumptions` | what happens when an assumption of the proof is false |
| `base_paper_recovery` | the base paper's kind of checks against the same lies |
| `scale_attacks`, `scale_cost`, `scale_line_out` | attacks, cost and speed on the 89-bus grid |

`prompt_injection` is not part of `run.py`, because it needs a model file and `llama-cpp-python`:
`python -m experiments.prompt_injection MODEL.gguf NAME THREADS START STOP [lie]`.

## Check of 29 December 2026

All of the above was run again from the raw files. 18 of 18 tests pass. Of 140 numbers in draft 1, 109 came out equal and 31 shifted a little:
the error limits of dataset copy 0 had first been measured on a different random sample of past states, and a few ties were decided by rounding.
No conclusion changed: the gate released no harmful step wherever its assumptions hold. Draft 2 uses the new numbers (`paper_numbers.json`);
the old ones are in `paper_numbers_draft1.json`. Two experiments were repeated and gave identical files.

## Read before using the results

- The proof trusts the signed day-ahead schedule. If an attacker rewrites it to fit the lie, the gate can be beaten (`broken_assumptions`).
- The error limits are measured on past data, not derived. The gate is only as good as they are.
- Grid and attacks are simulated. Only the load shapes come from real NYISO data. Check NYISO's terms before publishing data made from them.
- `base_style.py` is our reading of the base paper (Wang et al., Energies 2026). Its authors released no code.
- The language model results were made before voltage limits were added to the gate.

## Added 30 December 2026: a gate that need not trust the schedule

Used from draft 3 on. The schedule counts as one more source that may be false, and the gate falls back on a reference built from its own
records of the last seven days. `certgrid/reference.py` holds the reference, `experiments/false_schedule.py` the test, and
`python tally_false_schedule.py` prints the numbers. It is not part of `run.py`. After `run.py all`, run for each SEED from 0 to 4:

    python -m experiments.false_schedule SEED attack
    python -m experiments.false_schedule SEED cost PART 4        # PART 0 to 3
    python -m experiments.false_schedule SEED stressed

The tally counts every file in `results/`, so use either parts or whole runs of a test, not both.

The same test for recovery with dark areas is `experiments/false_schedule_recovery.py`. For each SEED from 0 to 4 run
`python -m experiments.false_schedule_recovery SEED attack PART 6` (PART 0 to 5) and `... SEED cost PART 4` (PART 0 to 3), then
`python tally_false_schedule_recovery.py`. Both tests are reported in draft 4.
