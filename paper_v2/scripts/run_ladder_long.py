"""Long-horizon extension (h = 168, 240, 336 h): forcing ladder F0/F1/F2b/F2/F3 with the same rolling-origin folds,
120 h label embargo and 2021-tuned LightGBM as the main study, plus a sensor x calendar-month climatology reference
(training rows only). F2b uses the long-lead GEFS matrix (leads to 384 h). Output: runs/ladder_long/preds.
usage: run_ladder_long.py <levels> <horizons>"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
levels = sys.argv[1].split(","); hs = [int(x) for x in sys.argv[2].split(",")]
OUT = C.ROOT / "paper_v2/runs/ladder_long/preds"; OUT.mkdir(parents=True, exist_ok=True); p = C.params()
for tgt in ["vwc", "logpsi"]:
    df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df)
    base = [c for c in X.columns if c not in ("ts", "sensor")]
    for h in hs:
        D0 = C.labelled(df, X, tgt, h)
        fpc = OUT / f"{tgt}_CLIM_h{h}.parquet"
        if not fpc.exists():          # climatology of the target month (training rows only)
            out = []
            for i in range(len(C.FOLDS) - 1):
                t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
                tr = D0[(D0.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H))]; te = D0[(D0.ts >= t0) & (D0.ts < t1)]
                if len(te) == 0 or len(tr) < 5000: continue
                cl = tr.assign(m=(tr.ts + pd.Timedelta(hours=h)).dt.month).groupby(["sensor", "m"]).y_future.mean()
                P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy()
                P["y_pred"] = cl.reindex(pd.MultiIndex.from_arrays([te.sensor, (te.ts + pd.Timedelta(hours=h)).dt.month])).to_numpy(); P["fold"] = i
                out.append(P)
            P = pd.concat(out); P["target"] = tgt; P["level"] = "CLIM"; P["horizon"] = h; P.to_parquet(fpc, index=False)
        for l in levels:
            fp = OUT / f"{tgt}_{l}_h{h}.parquet"
            if fp.exists(): continue
            t = time.time(); D, cols = C.design(D0, site, h, l, base)
            P = C.rolling_origin(D, cols, h, p); P["target"] = tgt; P["level"] = l; P["horizon"] = h
            P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
            e = P.y_pred - P.y_future
            print(f"{time.strftime('%H:%M:%S')} {tgt} {l} h={h} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)
