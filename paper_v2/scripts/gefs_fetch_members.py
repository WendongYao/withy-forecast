"""Fetch GEFSv12 00Z individual-member precipitation (gec00 + gep01..gep30, 0.5 deg, APCP only) point forecasts
for the Withy Beds site from the NOAA AWS archive. Same point rule as gefs_fetch.py (mean of 4 nearest grid points).
Resumable: one CSV per init date in paper_v2/data/gefs_members/. usage: gefs_fetch_members.py START END [budget_s] [threads]"""
import sys, time, pathlib as pl, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import gefs_fetch as gf
gf.WANT = [("APCP", ":APCP:surface:")]
MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
OUT = gf.ROOT / "paper_v2/data/gefs_members"; OUT.mkdir(parents=True, exist_ok=True)

def day(d, threads):
    fp = OUT / f"gefsm_{d}.csv"
    if fp.exists(): return 0
    jobs = [(d, m, l) for m in MEMBERS for l in gf.LEADS]
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(lambda a: gf.one(*a), jobs))
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(str(fp) + ".tmp", index=False); pl.Path(str(fp) + ".tmp").replace(fp)
    return len(df)

if __name__ == "__main__":
    start, end = pd.Timestamp(sys.argv[1]), pd.Timestamp(sys.argv[2])
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9; th = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    t0 = time.time(); n = 0
    for d in pd.date_range(start, end, freq="D"):
        if time.time() - t0 > budget: break
        try:
            k = day(d.strftime("%Y%m%d"), th); n += k > 0
            if n % 20 == 1: print(d.date(), f"{time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print("fail", d.date(), repr(e)[:160], flush=True)
    print(f"fetched {n} new days in {time.time()-t0:.0f}s; total on disk: {len(list(OUT.glob('gefsm_*.csv')))}", flush=True)
