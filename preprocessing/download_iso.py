#!/usr/bin/env python3
"""
preprocessing/download_iso.py

Downloads real-world operational electricity grid telemetry from U.S. Independent
System Operators (ISOs) using only Python stdlib + requests:
  - NYISO (New York ISO) — completely open, no API key required
  - CAISO (California ISO) — completely open via OASIS SingleZip, no API key required
  - PJM Interconnection — free API key via https://apiportal.pjm.com/
                          (set PJM_API_KEY env var or pass --pjm-key)

Usage:
  python3 -s preprocessing/download_iso.py --start 2024-06-01 --end 2024-08-31
  PJM_API_KEY=... python3 -s preprocessing/download_iso.py --start 2024-06-01 --end 2024-08-31
"""

import argparse
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone

import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISO_DIR = os.path.join(BASE_DIR, "dataset", "iso")

USER_AGENT = "SmartGrid-Sentinel-Research/1.0"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _month_starts(start_dt: datetime, end_dt: datetime):
    cur = datetime(start_dt.year, start_dt.month, 1)
    months = []
    while cur <= end_dt:
        months.append(cur)
        if cur.month == 12:
            cur = datetime(cur.year + 1, 1, 1)
        else:
            cur = datetime(cur.year, cur.month + 1, 1)
    return months


def _merge_csv_blobs(blobs: list) -> tuple[bytes, int]:
    """Merge multiple CSV byte payloads sharing a header into one CSV + row count."""
    header = None
    out_lines = []
    data_rows = 0
    for raw in blobs:
        text = raw.decode("utf-8", errors="replace").splitlines()
        non_empty = [ln for ln in text if ln.strip()]
        if not non_empty:
            continue
        if header is None:
            header = non_empty[0]
            out_lines.append(header)
            rows = non_empty[1:]
        else:
            rows = non_empty[1:] if non_empty[0] == header else non_empty
        out_lines.extend(rows)
        data_rows += len(rows)
    if not out_lines:
        return b"", 0
    return ("\n".join(out_lines) + "\n").encode("utf-8"), data_rows


def _get_with_retry(url: str, params=None, headers=None, retries: int = 3, backoff: float = 3.0):
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, headers=hdrs, timeout=60)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = backoff * attempt
                print(f"    [RETRY {attempt}/{retries}] HTTP {resp.status_code} -> sleeping {wait:.1f}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            last_err = exc
            if "NameResolutionError" in str(exc) or "Failed to resolve" in str(exc):
                raise RuntimeError(f"Network/DNS unreachable for {url}: {exc}") from exc
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise RuntimeError(f"GET failed for {url}: {last_err}")


# ── 1. NYISO (mis.nyiso.com) ──────────────────────────────────────────────────

def download_nyiso_feed(
    feed: str, start_dt: datetime, end_dt: datetime, out_dir: str, file_tag: str = None
) -> list:
    """Download NYISO monthly CSV ZIP archives (e.g. 'pal', 'rtfuelmix', 'realtime_zone')."""
    os.makedirs(out_dir, exist_ok=True)
    tag = file_tag or feed
    saved = []
    for m_dt in _month_starts(start_dt, end_dt):
        ym_tag = m_dt.strftime("%Y%m01")
        ym_short = m_dt.strftime("%Y%m")
        candidates = [
            f"https://mis.nyiso.com/public/csv/{feed}/{ym_tag}{tag}_csv.zip",
            f"https://mis.nyiso.com/public/csv/{feed}/{ym_short}{tag}_csv.zip",
        ]
        out_csv = os.path.join(out_dir, f"nyiso_{tag}_{ym_short}.csv")
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            print(f"  [NYISO:{feed}] {os.path.basename(out_csv)} already exists, skipping")
            saved.append(out_csv)
            continue

        resp = None
        used_url = None
        for url in candidates:
            try:
                r = _get_with_retry(url, retries=2, backoff=2.0)
                if r.content[:2] == b"PK":
                    resp = r
                    used_url = url
                    break
            except Exception as exc:
                if "Network/DNS unreachable" in str(exc):
                    raise
                continue

        if resp is None:
            print(f"  [NYISO:{feed}] Monthly ZIP unavailable for {ym_short}, trying daily CSVs...")
            blobs = []
            d = max(start_dt, m_dt)
            m_end = (datetime(m_dt.year + (m_dt.month == 12), (m_dt.month % 12) + 1, 1) - timedelta(days=1))
            d_end = min(end_dt, m_end)
            while d <= d_end:
                d_url = f"https://mis.nyiso.com/public/csv/{feed}/{d.strftime('%Y%m%d')}{tag}.csv"
                try:
                    dr = _get_with_retry(d_url, retries=2, backoff=1.5)
                    blobs.append(dr.content)
                except Exception as exc:
                    print(f"    [WARN] {d.strftime('%Y-%m-%d')} skipped ({exc})")
                d += timedelta(days=1)
            merged, nrows = _merge_csv_blobs(blobs)
            if nrows > 0:
                with open(out_csv, "wb") as f:
                    f.write(merged)
                print(f"  [NYISO:{feed}] Saved {os.path.basename(out_csv)} ({nrows:,} rows)")
                saved.append(out_csv)
            continue

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
            blobs = [zf.read(name) for name in csv_names]
        merged, nrows = _merge_csv_blobs(blobs)
        if nrows > 0:
            with open(out_csv, "wb") as f:
                f.write(merged)
            print(f"  [NYISO:{feed}] {used_url} -> {os.path.basename(out_csv)} ({nrows:,} rows)")
            saved.append(out_csv)
    return saved


# ── 2. CAISO (oasis.caiso.com) ────────────────────────────────────────────────

def download_caiso_report(
    queryname: str,
    market_run_id: str,
    start_dt: datetime,
    end_dt: datetime,
    out_dir: str,
    chunk_days: int = 7,
    extra_params: dict = None,
) -> list:
    """Download CAISO OASIS CSVs via SingleZip in date chunks."""
    os.makedirs(out_dir, exist_ok=True)
    base_url = "https://oasis.caiso.com/oasisapi/SingleZip"
    saved = []

    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end_dt)
        tag = f"{cur.strftime('%Y%m%d')}_{chunk_end.strftime('%Y%m%d')}"
        out_csv = os.path.join(out_dir, f"caiso_{queryname}_{market_run_id}_{tag}.csv")
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            print(f"  [CAISO:{queryname}] {os.path.basename(out_csv)} already exists, skipping")
            saved.append(out_csv)
            cur = chunk_end + timedelta(days=1)
            continue

        params = {
            "queryname": queryname,
            "market_run_id": market_run_id,
            "startdatetime": cur.strftime("%Y%m%dT00:00-0000"),
            "enddatetime": (chunk_end + timedelta(days=1)).strftime("%Y%m%dT00:00-0000"),
            "version": "1",
            "resultformat": "6",
        }
        if extra_params:
            params.update(extra_params)

        try:
            resp = _get_with_retry(base_url, params=params, retries=3, backoff=5.0)
            if resp.content[:2] != b"PK":
                snippet = resp.text[:250].replace("\n", " ")
                print(f"  [WARN] CAISO {queryname} {tag} returned non-ZIP response: {snippet}")
            else:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
                    if not csv_names:
                        xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
                        err_text = zf.read(xml_names[0]).decode("utf-8", errors="ignore")[:250] if xml_names else ""
                        print(f"  [WARN] CAISO {queryname} {tag} has no CSV inside ZIP: {err_text}")
                    else:
                        blobs = [zf.read(n) for n in csv_names]
                        merged, nrows = _merge_csv_blobs(blobs)
                        if nrows > 0:
                            with open(out_csv, "wb") as f:
                                f.write(merged)
                            print(f"  [CAISO:{queryname}] Saved {os.path.basename(out_csv)} ({nrows:,} rows)")
                            saved.append(out_csv)
        except Exception as exc:
            print(f"  [WARN] CAISO {queryname} {tag} failed: {exc}")

        time.sleep(2.5)  # respect CAISO OASIS throttling
        cur = chunk_end + timedelta(days=1)

    return saved


# ── 3. PJM (api.pjm.com, optional free API key) ───────────────────────────────

def download_pjm_feed(
    feed: str,
    api_key: str,
    start_dt: datetime,
    end_dt: datetime,
    out_dir: str,
    dt_col: str = "datetime_beginning_ept",
    chunk_days: int = 7,
) -> list:
    """Download PJM Data Miner 2 CSVs using user's API key."""
    os.makedirs(out_dir, exist_ok=True)
    url = f"https://api.pjm.com/api/v1/{feed}"
    headers = {"Ocp-Apim-Subscription-Key": api_key}
    saved = []

    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end_dt)
        tag = f"{cur.strftime('%Y%m%d')}_{chunk_end.strftime('%Y%m%d')}"
        out_csv = os.path.join(out_dir, f"pjm_{feed}_{tag}.csv")
        if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
            print(f"  [PJM:{feed}] {os.path.basename(out_csv)} already exists, skipping")
            saved.append(out_csv)
            cur = chunk_end + timedelta(days=1)
            continue

        params = {
            "rowCount": 50000,
            "startRow": 1,
            dt_col: f"{cur.strftime('%Y-%m-%d')} 00:00 to {chunk_end.strftime('%Y-%m-%d')} 23:59",
            "_csv": "true",
        }
        try:
            resp = _get_with_retry(url, params=params, headers=headers, retries=3, backoff=11.0)
            with open(out_csv, "wb") as f:
                f.write(resp.content)
            nrows = max(0, len(resp.content.splitlines()) - 1)
            print(f"  [PJM:{feed}] Saved {os.path.basename(out_csv)} ({nrows:,} rows)")
            saved.append(out_csv)
        except Exception as exc:
            print(f"  [WARN] PJM {feed} {tag} failed: {exc}")

        time.sleep(10.5)  # PJM non-member limit (~6 requests/min)
        cur = chunk_end + timedelta(days=1)
    return saved


def main():
    parser = argparse.ArgumentParser(description="Download real NYISO, CAISO, and PJM grid data.")
    parser.add_argument("--start", default="2024-06-01", help="Start date YYYY-MM-DD (default: 2024-06-01)")
    parser.add_argument("--end", default="2024-08-31", help="End date YYYY-MM-DD (default: 2024-08-31)")
    parser.add_argument("--pjm-key", default=os.environ.get("PJM_API_KEY", ""), help="Optional PJM API key")
    parser.add_argument("--isos", nargs="+", default=["nyiso", "caiso", "pjm"],
                        choices=["nyiso", "caiso", "pjm"], help="Which ISOs to download")
    args = parser.parse_args()

    start_dt = datetime.strptime(args.start, "%Y-%m-%d")
    end_dt = datetime.strptime(args.end, "%Y-%m-%d")
    os.makedirs(ISO_DIR, exist_ok=True)

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "date_range": {"start": args.start, "end": args.end},
        "files": {},
    }

    print("=" * 70)
    print(f"  SMARTGRID SENTINEL — REAL US ISO DATA DOWNLOADER ({args.start} .. {args.end})")
    print("=" * 70)

    if "nyiso" in args.isos:
        print("\n[1/3] Downloading NYISO (Real-Time Actual Load + Fuel Mix + LBMP)...")
        ny_dir = os.path.join(ISO_DIR, "nyiso")
        ny_files = []
        ny_files += download_nyiso_feed("pal", start_dt, end_dt, ny_dir)
        ny_files += download_nyiso_feed("rtfuelmix", start_dt, end_dt, ny_dir)
        ny_files += download_nyiso_feed("realtime", start_dt, end_dt, ny_dir, file_tag="realtime_zone")
        manifest["files"]["nyiso"] = [
            {"path": os.path.relpath(p, BASE_DIR), "sha256": _sha256_file(p)} for p in ny_files
        ]

    if "caiso" in args.isos:
        print("\n[2/3] Downloading CAISO OASIS (Actual Load + 5-min RTM LMPs)...")
        ca_dir = os.path.join(ISO_DIR, "caiso")
        ca_files = []
        ca_files += download_caiso_report("SLD_FCST", "ACTUAL", start_dt, end_dt, ca_dir, chunk_days=15)
        ca_files += download_caiso_report(
            "PRC_INTVL_LMP", "RTM", start_dt, end_dt, ca_dir,
            chunk_days=5, extra_params={"node": "TH_SP15_GEN-APND"},
        )
        manifest["files"]["caiso"] = [
            {"path": os.path.relpath(p, BASE_DIR), "sha256": _sha256_file(p)} for p in ca_files
        ]

    if "pjm" in args.isos:
        print("\n[3/3] Checking PJM Data Miner 2...")
        if not args.pjm_key:
            print("  [SKIP] No PJM_API_KEY provided.")
            print("         Get a free key at https://apiportal.pjm.com/ and re-run with:")
            print("         PJM_API_KEY=your_key python3 -s preprocessing/download_iso.py")
            manifest["files"]["pjm"] = []
        else:
            pj_dir = os.path.join(ISO_DIR, "pjm")
            pj_files = []
            pj_files += download_pjm_feed("hrl_load_metered", args.pjm_key, start_dt, end_dt, pj_dir)
            pj_files += download_pjm_feed("rt_hrl_lmps", args.pjm_key, start_dt, end_dt, pj_dir)
            manifest["files"]["pjm"] = [
                {"path": os.path.relpath(p, BASE_DIR), "sha256": _sha256_file(p)} for p in pj_files
            ]

    manifest_path = os.path.join(ISO_DIR, "download_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    total = sum(len(v) for v in manifest["files"].values())
    print(f"\n[DONE] Saved {total} file(s). Manifest -> {manifest_path}")
    if total == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
