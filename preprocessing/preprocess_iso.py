#!/usr/bin/env python3
"""
preprocessing/preprocess_iso.py

Builds leakage-free, non-IID Federated Learning datasets from real U.S. ISO
operational telemetry downloaded by preprocessing/download_iso.py:
  - client_nyiso: Real NYISO hourly zonal load telemetry
  - client_caiso: Real CAISO hourly TAC-area load telemetry
  - client_pjm:   Real PJM hourly metered load telemetry (when PJM CSVs exist)

Key scientific & cybersecurity properties:
  1. Chronological split (70% train / 15% val / 15% test) per ISO — zero
     temporal leakage across adjacent timestamps.
  2. Strict FL data locality — standardization (mean/std) is fit ONLY on each
     ISO client's own training split, never pooled across ISOs or test sets.
  3. Unified 14-feature physical + temporal representation across all ISOs so
     every FL client shares an identical neural-network input schema.
  4. Controlled cyber-physical attack benchmarks (FDIA, Scaling, Replay, Spike)
     injected ONLY into designated attack evaluation windows (and optional
     supervised-training windows via --train-attacks), clearly labeled and
     separable from raw normal ISO telemetry.

Usage:
  python3 -s preprocessing/preprocess_iso.py
  python3 -s preprocessing/preprocess_iso.py --train-attacks
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISO_RAW_DIR = os.path.join(BASE_DIR, "dataset", "iso")
ISO_OUT_DIR = os.path.join(BASE_DIR, "processed_data", "iso")

FEATURE_NAMES = [
    "total_load_mw",
    "load_diff_1",
    "load_diff_2",
    "load_pct_change_1",
    "load_roll_mean_6",
    "load_roll_std_6",
    "load_roll_mean_24",
    "load_roll_std_24",
    "load_residual_24",
    "subzone_dispersion",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

ATTACK_CLASSES = {
    0: "Normal",
    1: "FDIA",
    2: "Scaling",
    3: "Replay",
    4: "Spike",
}


# ── Raw ISO Parsers (hourly physical series) ──────────────────────────────────

def load_nyiso_hourly(nyiso_dir: str) -> list:
    """Aggregate NYISO 5-min zonal load ('pal') into hourly (ts, total_mw, dispersion)."""
    paths = sorted(glob.glob(os.path.join(nyiso_dir, "nyiso_pal_*.csv")))
    if not paths:
        return []

    # (hour_dt, zone) -> list of MW readings within that hour
    bucket = defaultdict(list)
    for p in paths:
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts_raw = (row.get("Time Stamp") or "").strip()
                zone = (row.get("Name") or "").strip()
                val_raw = (row.get("Load") or "").strip()
                if not ts_raw or not zone or not val_raw:
                    continue
                try:
                    dt = datetime.strptime(ts_raw, "%m/%d/%Y %H:%M:%S")
                    hour_dt = dt.replace(minute=0, second=0, microsecond=0)
                    mw = float(val_raw)
                except ValueError:
                    continue
                bucket[(hour_dt, zone)].append(mw)

    by_hour = defaultdict(dict)
    for (hour_dt, zone), vals in bucket.items():
        by_hour[hour_dt][zone] = sum(vals) / len(vals)

    series = []
    for hour_dt in sorted(by_hour):
        zone_vals = list(by_hour[hour_dt].values())
        if len(zone_vals) < 5:
            continue
        total_mw = sum(zone_vals)
        disp = statistics.pstdev(zone_vals) if len(zone_vals) > 1 else 0.0
        series.append((hour_dt, total_mw, disp))
    return series


def load_caiso_hourly(caiso_dir: str) -> list:
    """Aggregate CAISO SLD_FCST ACTUAL load into hourly (ts, total_mw, dispersion)."""
    paths = sorted(glob.glob(os.path.join(caiso_dir, "caiso_SLD_FCST_ACTUAL_*.csv")))
    if not paths:
        return []

    by_hour = defaultdict(dict)
    for p in paths:
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts_raw = (row.get("INTERVALSTARTTIME_GMT") or "").strip()
                tac = (row.get("TAC_AREA_NAME") or "").strip()
                val_raw = (row.get("MW") or "").strip()
                if not ts_raw or not tac or not val_raw:
                    continue
                try:
                    # e.g. 2024-06-01T03:00:00-00:00
                    dt = datetime.fromisoformat(ts_raw.replace("-00:00", "+00:00"))
                    hour_dt = dt.replace(tzinfo=None, minute=0, second=0, microsecond=0)
                    mw = float(val_raw)
                except ValueError:
                    continue
                by_hour[hour_dt][tac] = mw

    series = []
    for hour_dt in sorted(by_hour):
        tac_map = by_hour[hour_dt]
        sub_vals = [v for k, v in tac_map.items() if k != "CA ISO-TAC"]
        total_mw = tac_map.get("CA ISO-TAC", sum(sub_vals))
        if total_mw <= 0:
            continue
        disp = statistics.pstdev(sub_vals) if len(sub_vals) > 1 else 0.0
        series.append((hour_dt, total_mw, disp))
    return series


def _load_pjm_eia930_xlsx(xlsx_path: str, target_year: int = 2024, subregion_names: list = None) -> tuple:
    """
    Parse EIA-930 PJM.xlsx ('Published Hourly Data') for target_year.
    Returns (rto_series, subregion_series_dict) where rto_series has genuine
    20-subregion dispersion and subregion_series_dict maps requested Subregion
    column names to hourly (ts, mw, 0.0).
    """
    if not os.path.exists(xlsx_path):
        return [], {}

    excel_epoch = datetime(1899, 12, 30)
    by_hour = {}
    sub_by_hour = defaultdict(dict)
    subregion_names = subregion_names or []

    with zipfile.ZipFile(xlsx_path) as z:
        if "xl/worksheets/sheet1.xml" not in z.namelist():
            return [], {}
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            for _, elem in ET.iterparse(z.open("xl/sharedStrings.xml"), events=("end",)):
                if elem.tag.endswith("si"):
                    ss.append("".join(t.text or "" for t in elem.iter() if t.tag.endswith("t")))
                    elem.clear()

        col_map = {}
        sub_cols = {}
        with z.open("xl/worksheets/sheet1.xml") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if not elem.tag.endswith("row"):
                    continue
                vals = {}
                for c in elem:
                    ref = c.attrib.get("r", "")
                    col = "".join(ch for ch in ref if ch.isalpha())
                    t = c.attrib.get("t")
                    v = None
                    for ch in c:
                        if ch.tag.endswith("v"):
                            v = ch.text
                    if t == "s" and v is not None:
                        v = ss[int(v)]
                    vals[col] = v
                elem.clear()

                if not col_map:
                    col_map = {v: k for k, v in vals.items() if v}
                    sub_cols = {name: col for name, col in col_map.items() if name.startswith("Subregion ")}
                    continue

                utc_col = col_map.get("UTC time", "B")
                dem_col = col_map.get("Demand", "I")
                imp_col = col_map.get("Imputed demand", "L")
                utc_raw = vals.get(utc_col)
                if not utc_raw:
                    continue
                try:
                    dt = excel_epoch + timedelta(days=float(utc_raw) + 1e-6)
                    hour_dt = dt.replace(minute=0, second=0, microsecond=0)
                    if target_year and hour_dt.year != target_year:
                        continue
                    dem_raw = vals.get(dem_col)
                    if dem_raw is None or dem_raw == "":
                        dem_raw = vals.get(imp_col)
                    if dem_raw is None or dem_raw == "":
                        continue
                    mw = float(dem_raw)
                    if mw <= 0:
                        continue
                except ValueError:
                    continue

                sub_vals = []
                for sname, scol in sub_cols.items():
                    sv_raw = vals.get(scol)
                    if sv_raw not in (None, ""):
                        try:
                            sv = float(sv_raw)
                            sub_vals.append(sv)
                            if sname in subregion_names and sv > 0:
                                sub_by_hour[sname][hour_dt] = sv
                        except ValueError:
                            pass
                disp = statistics.pstdev(sub_vals) if len(sub_vals) > 1 else 0.0
                by_hour[hour_dt] = (mw, disp)

    rto_series = [(h, by_hour[h][0], by_hour[h][1]) for h in sorted(by_hour)]
    sub_series = {
        sname: [(h, sub_by_hour[sname][h], -1.0) for h in sorted(sub_by_hour[sname])]
        for sname in subregion_names
    }
    return rto_series, sub_series


def load_pjm_hourly(pjm_dir: str) -> list:
    """Aggregate PJM hrl_load_metered CSVs (or fallback EIA-930 PJM.xlsx) into hourly (ts, total_mw, dispersion)."""
    paths = sorted(glob.glob(os.path.join(pjm_dir, "pjm_hrl_load_metered_*.csv")))
    if not paths:
        for candidate in (
            os.path.join(pjm_dir, "PJM.xlsx"),
            os.path.join(BASE_DIR, "dataset", "PJM.xlsx"),
        ):
            series, _ = _load_pjm_eia930_xlsx(candidate, target_year=2024)
            if series:
                return series
        return []

    by_hour = defaultdict(dict)
    for p in paths:
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts_raw = (row.get("datetime_beginning_ept") or row.get("datetime_beginning_utc") or "").strip()
                zone = (row.get("zone") or row.get("load_area") or "RTO").strip()
                val_raw = (row.get("mw") or "").strip()
                if not ts_raw or not val_raw:
                    continue
                try:
                    dt = datetime.fromisoformat(ts_raw.replace("Z", ""))
                    hour_dt = dt.replace(minute=0, second=0, microsecond=0)
                    mw = float(val_raw)
                except ValueError:
                    continue
                by_hour[hour_dt][zone] = mw

    series = []
    for hour_dt in sorted(by_hour):
        vals = list(by_hour[hour_dt].values())
        total_mw = by_hour[hour_dt].get("RTO", sum(vals))
        disp = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        series.append((hour_dt, total_mw, disp))
    return series


# ── Feature Engineering ───────────────────────────────────────────────────────

def build_feature_rows(series: list) -> list:
    """Convert raw hourly (dt, total_mw, disp) into 14-feature records."""
    if len(series) < 30:
        return []

    rows = []
    loads = [x[1] for x in series]
    for i in range(24, len(series)):
        dt, mw, disp = series[i]
        prev1 = loads[i - 1]
        prev2 = loads[i - 2]
        w6 = loads[i - 5 : i + 1]
        w24 = loads[i - 23 : i + 1]

        mean6 = sum(w6) / 6.0
        std6 = statistics.pstdev(w6)
        mean24 = sum(w24) / 24.0
        std24 = statistics.pstdev(w24)

        hour_rad = 2.0 * math.pi * dt.hour / 24.0
        dow_rad = 2.0 * math.pi * dt.weekday() / 7.0

        feats = [
            mw,
            mw - prev1,
            mw - prev2,
            (mw - prev1) / max(abs(prev1), 1.0),
            mean6,
            std6,
            mean24,
            std24,
            mw - mean24,
            (max(w24) - min(w24)) if disp < 0 else disp,
            math.sin(hour_rad),
            math.cos(hour_rad),
            math.sin(dow_rad),
            math.cos(dow_rad),
        ]
        rows.append({
            "timestamp": dt.isoformat(),
            "raw_load_mw": mw,
            "raw_disp": disp,
            "features": feats,
            "attack_class": 0,
            "is_attack": 0,
        })
    return rows


# ── Cyber-Physical Attack Injection (strictly labeled, post-split) ────────────

def inject_cyber_physical_attacks(raw_series_slice: list, seed: int = 42, attack_ratio: float = 0.22) -> list:
    """
    Inject realistic, physics-grounded cyber-physical telemetry attacks onto a
    clean ISO time-series slice (val or test, or optional train), then extract
    features from the resulting attacked stream so lag/rolling features reflect
    how an online detector actually observes the attack.
    """
    if len(raw_series_slice) < 40:
        return build_feature_rows(raw_series_slice)

    rng = random.Random(seed)
    attacked = list(raw_series_slice)
    labels = [0] * len(attacked)

    loads = [x[1] for x in attacked]
    global_std = max(statistics.pstdev(loads), 1.0)

    n = len(attacked)
    target_attack_pts = int(n * attack_ratio)
    assigned = 0
    cursor = 26  # leave initial 24-hour warm-up clean

    attack_types = [1, 2, 3, 4]  # FDIA, Scaling, Replay, Spike
    a_idx = 0
    while cursor < n - 8 and assigned < target_attack_pts:
        atype = attack_types[a_idx % len(attack_types)]
        a_idx += 1
        win = 1 if atype == 4 else rng.randint(4, 8)
        if cursor + win >= n:
            break

        if atype == 1:
            # FDIA: stealthy smooth drift bias (0.45..0.95 * global_std)
            sign = rng.choice([-1.0, 1.0])
            amp = rng.uniform(0.45, 0.95) * global_std
            for k in range(win):
                dt, mw, disp = attacked[cursor + k]
                ramp = math.sin(math.pi * (k + 1) / (win + 1))
                attacked[cursor + k] = (dt, mw + sign * amp * ramp, disp * (1.0 + 0.15 * ramp))
                labels[cursor + k] = 1
        elif atype == 2:
            # Scaling: multiplicative bias (0.80..0.88 or 1.12..1.22)
            scale = rng.choice([rng.uniform(0.80, 0.88), rng.uniform(1.12, 1.22)])
            for k in range(win):
                dt, mw, disp = attacked[cursor + k]
                attacked[cursor + k] = (dt, mw * scale, disp * scale)
                labels[cursor + k] = 2
        elif atype == 3:
            # Replay: freeze/repeat stale telemetry from 12 hours earlier
            ref_idx = max(0, cursor - 12)
            _, stale_mw, stale_disp = raw_series_slice[ref_idx]
            for k in range(win):
                dt, _, _ = attacked[cursor + k]
                attacked[cursor + k] = (dt, stale_mw, stale_disp)
                labels[cursor + k] = 3
        elif atype == 4:
            # Spike: sudden RTU telemetry spoof impulse
            sign = rng.choice([-1.0, 1.0])
            delta = sign * rng.uniform(1.8, 3.0) * global_std
            dt, mw, disp = attacked[cursor]
            attacked[cursor] = (dt, max(0.0, mw + delta), disp * 1.4)
            labels[cursor] = 4

        assigned += win
        cursor += win + rng.randint(10, 22)

    feat_rows = build_feature_rows(attacked)
    for idx, row in enumerate(feat_rows):
        cls = labels[idx + 24]
        row["attack_class"] = cls
        row["is_attack"] = 1 if cls > 0 else 0
    return feat_rows


# ── Local Client Scaling & Persistence ────────────────────────────────────────

def fit_local_scaler(train_rows: list) -> tuple[list, list]:
    """Fit z-score mean & std strictly on this client's own training rows."""
    n_feat = len(FEATURE_NAMES)
    means = []
    stds = []
    for j in range(n_feat):
        col = [r["features"][j] for r in train_rows]
        m = sum(col) / len(col)
        s = statistics.pstdev(col)
        means.append(m)
        stds.append(s if s > 1e-8 else 1.0)
    return means, stds


def apply_scaler(rows: list, means: list, stds: list) -> list:
    out = []
    for r in rows:
        scaled = [(v - m) / s for v, m, s in zip(r["features"], means, stds)]
        out.append({
            "timestamp": r["timestamp"],
            "features": scaled,
            "attack_class": r["attack_class"],
            "is_attack": r["is_attack"],
        })
    return out


def write_split_csv(path: str, rows: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp"] + FEATURE_NAMES + ["attack_class", "is_attack"])
        for r in rows:
            w.writerow(
                [r["timestamp"]]
                + [f"{v:.6f}" for v in r["features"]]
                + [r["attack_class"], r["is_attack"]]
            )


def process_iso(
    iso_name: str,
    series: list,
    seed: int,
    train_attacks: bool,
    out_root: str = ISO_OUT_DIR,
    dir_name: str = None,
) -> dict:
    n = len(series)
    if n < 120:
        print(f"  [SKIP] {iso_name}: insufficient hourly rows ({n})")
        return {}

    # Strict chronological split: 70% train | 15% val | 15% test
    i_tr = int(n * 0.70)
    i_va = int(n * 0.85)
    raw_train = series[:i_tr]
    raw_val = series[i_tr:i_va]
    raw_test = series[i_va:]

    train_rows = (
        inject_cyber_physical_attacks(raw_train, seed=seed, attack_ratio=0.18)
        if train_attacks
        else build_feature_rows(raw_train)
    )
    val_rows = inject_cyber_physical_attacks(raw_val, seed=seed + 100, attack_ratio=0.25)
    test_rows = inject_cyber_physical_attacks(raw_test, seed=seed + 200, attack_ratio=0.25)

    means, stds = fit_local_scaler(train_rows)
    tr_scaled = apply_scaler(train_rows, means, stds)
    va_scaled = apply_scaler(val_rows, means, stds)
    te_scaled = apply_scaler(test_rows, means, stds)

    cdir = os.path.join(out_root, dir_name or f"client_{iso_name}")
    write_split_csv(os.path.join(cdir, "train.csv"), tr_scaled)
    write_split_csv(os.path.join(cdir, "val.csv"), va_scaled)
    write_split_csv(os.path.join(cdir, "test.csv"), te_scaled)

    with open(os.path.join(cdir, "local_scaler.json"), "w") as f:
        json.dump({"features": FEATURE_NAMES, "mean": means, "std": stds}, f, indent=2)

    stats = {
        "iso": iso_name,
        "raw_hourly_rows": n,
        "time_span": {"start": series[0][0].isoformat(), "end": series[-1][0].isoformat()},
        "splits": {
            "train": {"rows": len(tr_scaled), "attack_rows": sum(r["is_attack"] for r in tr_scaled)},
            "val": {"rows": len(va_scaled), "attack_rows": sum(r["is_attack"] for r in va_scaled)},
            "test": {"rows": len(te_scaled), "attack_rows": sum(r["is_attack"] for r in te_scaled)},
        },
    }
    print(
        f"  [ISO:{iso_name.upper()}] raw_hours={n:,} | "
        f"train={len(tr_scaled):,} (atk={stats['splits']['train']['attack_rows']}) | "
        f"val={len(va_scaled):,} (atk={stats['splits']['val']['attack_rows']}) | "
        f"test={len(te_scaled):,} (atk={stats['splits']['test']['attack_rows']})"
    )
    return stats


def load_nyiso_zones(nyiso_dir: str, zones: list) -> dict:
    """Load selected NYISO zones as independent hourly (ts, mw, -1.0) series."""
    paths = sorted(glob.glob(os.path.join(nyiso_dir, "nyiso_pal_*.csv")))
    bucket = defaultdict(list)
    zset = set(zones)
    for p in paths:
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                zone = (row.get("Name") or "").strip()
                if zone not in zset:
                    continue
                ts_raw = (row.get("Time Stamp") or "").strip()
                val_raw = (row.get("Load") or "").strip()
                if not ts_raw or not val_raw:
                    continue
                try:
                    dt = datetime.strptime(ts_raw, "%m/%d/%Y %H:%M:%S")
                    hour_dt = dt.replace(minute=0, second=0, microsecond=0)
                    mw = float(val_raw)
                except ValueError:
                    continue
                bucket[(zone, hour_dt)].append(mw)

    out = {z: [] for z in zones}
    by_zone = defaultdict(dict)
    for (z, h), vals in bucket.items():
        by_zone[z][h] = sum(vals) / len(vals)
    for z in zones:
        out[z] = [(h, by_zone[z][h], -1.0) for h in sorted(by_zone[z])]
    return out


def load_caiso_tacs(caiso_dir: str, tacs: list) -> dict:
    """Load selected CAISO TAC areas as independent hourly (ts, mw, -1.0) series."""
    paths = sorted(glob.glob(os.path.join(caiso_dir, "caiso_SLD_FCST_ACTUAL_*.csv")))
    tset = set(tacs)
    by_tac = defaultdict(dict)
    for p in paths:
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                tac = (row.get("TAC_AREA_NAME") or "").strip()
                if tac not in tset:
                    continue
                ts_raw = (row.get("INTERVALSTARTTIME_GMT") or "").strip()
                val_raw = (row.get("MW") or "").strip()
                if not ts_raw or not val_raw:
                    continue
                try:
                    dt = datetime.fromisoformat(ts_raw.replace("-00:00", "+00:00"))
                    hour_dt = dt.replace(tzinfo=None, minute=0, second=0, microsecond=0)
                    mw = float(val_raw)
                except ValueError:
                    continue
                if mw > 0:
                    by_tac[tac][hour_dt] = mw
    return {t: [(h, by_tac[t][h], -1.0) for h in sorted(by_tac[t])] for t in tacs}


def build_regional_10_clients(train_attacks: bool):
    """Build 10 regional utility clients (4 NYISO + 3 CAISO + 3 PJM) under processed_data/iso_10/."""
    out_10 = os.path.join(BASE_DIR, "processed_data", "iso_10")
    os.makedirs(out_10, exist_ok=True)
    ny_zones = ["N.Y.C.", "LONGIL", "WEST", "CENTRL"]
    ca_tacs = ["PGE-TAC", "SCE-TAC", "NEVP"]
    pj_subs = ["Subregion AEP", "Subregion DOM", "Subregion CE"]

    ny_map = load_nyiso_zones(os.path.join(ISO_RAW_DIR, "nyiso"), ny_zones)
    ca_map = load_caiso_tacs(os.path.join(ISO_RAW_DIR, "caiso"), ca_tacs)
    _, pj_map = _load_pjm_eia930_xlsx(os.path.join(BASE_DIR, "dataset", "PJM.xlsx"), 2024, pj_subs)

    regional_list = (
        [(f"nyiso_{z}", ny_map[z]) for z in ny_zones]
        + [(f"caiso_{t}", ca_map[t]) for t in ca_tacs]
        + [(f"pjm_{s.replace('Subregion ', '')}", pj_map[s]) for s in pj_subs]
    )

    print("\n[SPLIT] Building 10 regional utility clients -> processed_data/iso_10/")
    summary_10 = {"clients": {}}
    for idx, (label, series) in enumerate(regional_list, 1):
        cname = f"client_{idx}"
        res = process_iso(
            label,
            series,
            seed=1000 + idx * 17,
            train_attacks=train_attacks,
            out_root=out_10,
            dir_name=cname,
        )
        if res:
            summary_10["clients"][cname] = res
    with open(os.path.join(out_10, "iso10_summary.json"), "w") as f:
        json.dump(summary_10, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Preprocess real ISO datasets for FL.")
    parser.add_argument("--train-attacks", action="store_true",
                        help="Also inject labeled cyber-physical attacks into train split for supervised FL.")
    args = parser.parse_args()

    os.makedirs(ISO_OUT_DIR, exist_ok=True)
    with open(os.path.join(ISO_OUT_DIR, "feature_columns.txt"), "w") as f:
        f.write("\n".join(FEATURE_NAMES) + "\n")

    print("=" * 70)
    print("  SMARTGRID SENTINEL — CHRONOLOGICAL NON-IID ISO PREPROCESSING")
    print("=" * 70)

    loaders = {
        "nyiso": (load_nyiso_hourly(os.path.join(ISO_RAW_DIR, "nyiso")), 42),
        "caiso": (load_caiso_hourly(os.path.join(ISO_RAW_DIR, "caiso")), 142),
        "pjm": (load_pjm_hourly(os.path.join(ISO_RAW_DIR, "pjm")), 242),
    }

    summary = {
        "features": FEATURE_NAMES,
        "attack_classes": ATTACK_CLASSES,
        "train_attacks_enabled": args.train_attacks,
        "clients": {},
    }
    for name, (series, seed) in loaders.items():
        if not series:
            print(f"  [INFO] No raw CSVs found for {name}, skipping.")
            continue
        res = process_iso(name, series, seed=seed, train_attacks=args.train_attacks)
        if res:
            summary["clients"][name] = res

    summary_path = os.path.join(ISO_OUT_DIR, "iso_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    build_regional_10_clients(train_attacks=args.train_attacks)

    print(f"\n[DONE] Processed ISO client splits -> {ISO_OUT_DIR}/")
    print(f"       Summary -> {summary_path}")


if __name__ == "__main__":
    main()
