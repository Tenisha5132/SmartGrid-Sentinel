"""Runs everything, in order. Finished parts are skipped, so it can be stopped and started again.

python run.py all          data, limits, tests, demo, experiments, figures, comparison with the paper draft
python run.py quick        the same path with two cases per experiment, on one dataset copy, into results_quick/
python run.py demo         one attack, step by step, with and without the gate
python run.py data | limits | tests | experiments | figures | compare
Options: --jobs N (default: number of cores)   --nyiso DIR (folder with palMM.zip and isolfMM.zip already downloaded)"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("what", choices=["all", "quick", "demo", "data", "limits", "tests", "experiments", "figures", "compare"])
ap.add_argument("--jobs", type=int, default=os.cpu_count())
ap.add_argument("--nyiso", type=Path, default=ROOT / "data" / "nyiso")
a = ap.parse_args()
QUICK = a.what == "quick"
SEEDS, SEEDS89 = ([0], [0]) if QUICK else (range(5), range(3))
RESULTS = Path(os.environ.get("CERTGRID_RESULTS", ROOT / ("results_quick" if QUICK else "results")))
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CERTGRID_RESULTS": str(RESULTS), **({"CERTGRID_QUICK": "1"} if QUICK else {})}


def run(jobs, workers=None):
    """jobs: (file it makes, case, module and arguments). Runs those whose file is missing."""
    (ROOT / "logs").mkdir(exist_ok=True)

    def one(job):
        out, case, args = job
        if Path(out).exists():
            return True
        t, log = time.time(), ROOT / "logs" / ("quick_" * QUICK + "_".join(Path(str(x)).name for x in args) + f"_{case}.log")
        with open(log, "w") as f:
            ok = subprocess.run([PY, "-m", *map(str, args)], cwd=ROOT, env={**ENV, "CERTGRID_CASE": case}, stdout=f, stderr=subprocess.STDOUT).returncode == 0
        print(f"{'done  ' if ok else 'FAILED'} {' '.join(map(str, args))} ({time.time() - t:.0f} s)" + ("" if ok else f", see {log}"), flush=True)
        return ok
    with ThreadPoolExecutor(workers or a.jobs) as pool:
        if not all(pool.map(one, jobs)):
            sys.exit("Stopped: something failed.")


def data():
    a.nyiso.mkdir(parents=True, exist_ok=True)
    for m in range(1, 13):
        for feed in ("pal", "isolf"):
            f = a.nyiso / f"{feed}{m:02d}.zip"
            if not f.exists():
                print("downloading", f.name, flush=True)
                urllib.request.urlretrieve(f"https://mis.nyiso.com/public/csv/{feed}/2024{m:02d}01{feed}_csv.zip", f"{f}.part")
                os.replace(f"{f}.part", f)
    load = ROOT / "data" / "load"
    load.mkdir(parents=True, exist_ok=True)
    run([(load / "nyiso_forecast.parquet", "39", ["dataset.prepare_load", a.nyiso, load])])
    run([(ROOT / f"data/39/seed_{s}/meta.json", "39", ["dataset.generate", load, ROOT / f"data/39/seed_{s}", "--seed", s]) for s in SEEDS], 1)
    run([(ROOT / f"data/89/seed_{s}/labels.parquet", "89", ["dataset.generate89", load, s]) for s in SEEDS89])


def limits():
    """Error limits of the gate for the full grid and every single line out, and the detector's features."""
    run([(ROOT / f"cache/39/done_{s}", "39", ["experiments.calibrate", s]) for s in SEEDS] + [(ROOT / f"cache/89/done_{s}", "89", ["experiments.calibrate", s]) for s in SEEDS89])
    run([(ROOT / f"cache/39/feat_{s}.npz", "39", ["certgrid.features", s]) for s in SEEDS], 2)


def experiments():
    job = lambda name, s, case="39", *more: (RESULTS / f"{'_'.join(map(str, [name, s, *more]))}.json", case, [f"experiments.{name}", s, *more])
    run([job("combined_campaign", s) for s in SEEDS] + [job("broken_assumptions", s) for s in SEEDS]
        + [job(e, s) for e in ("supplier_groups", "hijacked_recovery", "whole_loop", "hijacked_defender", "line_opening", "honest_recovery", "base_paper_recovery", "decision_points", "poisoned_detector") for s in SEEDS])
    run([job("confirm_sites", s) for s in SEEDS] + [job("smaller_errors", s) for s in SEEDS if s < 4])       # these start from the combined campaign's moments
    parts = lambda split: [(s, p) for s in SEEDS89 for p in ((0, 1) if s == split and not QUICK else (0,))]
    run([job("scale_line_out", s, "89") for s in SEEDS89] + [job("scale_attacks", s, "89", p) for s, p in parts(0)] + [job("scale_cost", s, "89", p) for s, p in parts(1)])


def module(*args):
    if subprocess.run([PY, *args], cwd=ROOT, env=ENV).returncode:
        sys.exit("Stopped: something failed.")


tests = lambda: module("-m", "pytest", "-q", "tests")
figures = lambda: module("-m", "figures.make")
compare = lambda: module("compare.py")
STEPS = dict(data=data, limits=limits, tests=tests, experiments=experiments, figures=figures, compare=compare, demo=lambda: module("demo.py"))
for step in (["data", "limits", "tests", "demo", "experiments", "figures"] + ["compare"] * (not QUICK) if a.what in ("all", "quick") else [a.what]):
    print(f"== {step}", flush=True)
    STEPS[step]()
