"""Fetch GEFSv12 00Z ensemble-mean (geavg, 0.5 deg) point forecasts for the Withy Beds site from the NOAA AWS archive.
Byte-range requests via .idx (only the needed GRIB messages), point value = mean of 4 nearest grid points.
Resumable: one CSV per init date in paper_v2/data/gefs/. usage: gefs_fetch.py START END [time_budget_s] [threads]"""
import sys, time, pathlib as pl, datetime as dt, requests, numpy as np, pandas as pd, eccodes
from concurrent.futures import ThreadPoolExecutor
ROOT = pl.Path(__file__).resolve().parents[2]; OUT = ROOT / "paper_v2/data/gefs"; OUT.mkdir(parents=True, exist_ok=True)
LAT, LON = 51.28, -0.37
BASE = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/atmos/pgrb2ap5/{m}.t00z.pgrb2a.0p50.f{l:03d}"
LEADS = list(range(6, 151, 6)); MEMBERS = ["geavg"]
WANT = [("APCP", ":APCP:surface:"), ("TMP2m", ":TMP:2 m above ground:"), ("RH2m", ":RH:2 m above ground:"), ("DSWRF", ":DSWRF:surface:")]
S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=3))

def ranges(url):
    lines = S.get(url + ".idx", timeout=30).text.strip().splitlines()
    off = [int(l.split(":")[1]) for l in lines]
    out = []
    for i, l in enumerate(lines):
        for name, pat in WANT:
            if pat in l:
                out.append((name, off[i], off[i + 1] - 1 if i + 1 < len(lines) else None, l.split(":")[5]))
    return out

def point(msg):
    gid = eccodes.codes_new_from_message(msg)
    try:
        nn = eccodes.codes_grib_find_nearest(gid, LAT, LON, npoints=4)
        return float(np.mean([n["value"] for n in nn]))
    finally:
        eccodes.codes_release(gid)

def one(d, m, l):
    url = BASE.format(d=d, m=m, l=l); rows = []
    for name, a, b, step in ranges(url):
        r = S.get(url, headers={"Range": f"bytes={a}-{'' if b is None else b}"}, timeout=60); r.raise_for_status()
        rows.append(dict(init=d, member=m, lead=l, var=name, step=step, value=point(r.content)))
    return rows

def day(d, threads):
    fp = OUT / f"gefs_{d}.csv"
    if fp.exists(): return 0
    jobs = [(d, m, l) for m in MEMBERS for l in LEADS]
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(lambda a: one(*a), jobs))
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(str(fp) + ".tmp", index=False); pl.Path(str(fp) + ".tmp").replace(fp)
    return len(df)

if __name__ == "__main__":
    start, end = pd.Timestamp(sys.argv[1]), pd.Timestamp(sys.argv[2])
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9; th = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    t0 = time.time(); n = 0
    for d in pd.date_range(start, end, freq="D"):
        if time.time() - t0 > budget: break
        try:
            k = day(d.strftime("%Y%m%d"), th); n += k > 0
        except Exception as e:
            print("fail", d.date(), repr(e)[:120], flush=True)
    done = len(list(OUT.glob("gefs_*.csv")))
    print(f"fetched {n} new days in {time.time()-t0:.0f}s; total days on disk: {done}", flush=True)
