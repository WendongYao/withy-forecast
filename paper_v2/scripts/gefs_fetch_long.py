"""Long-lead extension: GEFSv12 00Z ensemble-mean (geavg, 0.5 deg) leads 156-384 h for the same 1000 init dates,
same variables and point rule as gefs_fetch.py. One CSV per init date in paper_v2/data/gefs_long/.
usage: gefs_fetch_long.py START END [budget_s] [threads]"""
import sys, time, pathlib as pl, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import gefs_fetch as gf
OUT = gf.ROOT / "paper_v2/data/gefs_long"; OUT.mkdir(parents=True, exist_ok=True); LEADS = list(range(156, 385, 6))
def day(d, threads):
    fp = OUT / f"gefsL_{d}.csv"
    if fp.exists(): return 0
    with ThreadPoolExecutor(threads) as ex: res = list(ex.map(lambda l: gf.one(d, "geavg", l), LEADS))
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(str(fp) + ".tmp", index=False); pl.Path(str(fp) + ".tmp").replace(fp); return len(df)
if __name__ == "__main__":
    start, end = pd.Timestamp(sys.argv[1]), pd.Timestamp(sys.argv[2])
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9; th = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    t0 = time.time(); n = 0
    for d in pd.date_range(start, end, freq="D"):
        if time.time() - t0 > budget: break
        for attempt in range(3):
            try:
                n += day(d.strftime("%Y%m%d"), th) > 0; break
            except Exception as e:
                print("retry", d.date(), repr(e)[:120], flush=True); time.sleep(20)
        if n % 50 == 1: print(d.date(), f"{time.time()-t0:.0f}s", flush=True)
    print(f"fetched {n} new days in {time.time()-t0:.0f}s; total on disk: {len(list(OUT.glob('gefsL_*.csv')))}", flush=True)
