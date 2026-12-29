"""Turn NYISO 2024 zips into two 5-minute tables: actual load and the forecast posted the day before.
Usage: python -m dataset.prepare_load RAW_DIR OUT_DIR   (RAW_DIR holds palMM.zip and isolfMM.zip, see README)"""
import glob
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

raw, out = sys.argv[1:3]


def read(feed):
    parts = []
    for z in sorted(glob.glob(os.path.join(raw, f"{feed}[0-9][0-9].zip"))):
        with zipfile.ZipFile(z) as f:
            for name in sorted(f.namelist()):
                parts.append(pd.read_csv(io.BytesIO(f.read(name))).assign(src=name))
    return pd.concat(parts)


idx = pd.date_range("2024-01-01 05:00", "2025-01-01 04:55", freq="5min")  # UTC
p = read("pal")
p["utc"] = pd.to_datetime(p["Time Stamp"], format="%m/%d/%Y %H:%M:%S") + pd.to_timedelta(np.where(p["Time Zone"] == "EST", 5, 4), unit="h")
w = p.pivot_table(index="utc", columns="Name", values="Load").sort_index()
load = w.reindex(w.index.union(idx)).interpolate("time", limit_area="inside").reindex(idx).ffill()

f = read("isolf")
f["t"] = pd.to_datetime(f["Time Stamp"], format="%m/%d/%Y %H:%M")
f = f[f.t.dt.normalize() == pd.to_datetime(f.src.str[:8]) + pd.Timedelta(days=1)].drop_duplicates("t").set_index("t")
f = f.drop(columns=["Time Stamp", "src", "NYISO"]).rename(columns=str.upper)[load.columns]
f = f.reindex(pd.date_range(f.index.min(), f.index.max(), freq="5min")).interpolate(limit_area="inside").ffill()
local = idx.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
fc = f.reindex(local).set_axis(idx)
load.to_parquet(os.path.join(out, "nyiso_load.parquet"))
fc.to_parquet(os.path.join(out, "nyiso_forecast.parquet"))  # first day is empty: no earlier forecast
