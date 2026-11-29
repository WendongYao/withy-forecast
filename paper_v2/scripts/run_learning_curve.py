"""Training-history length: same folds/embargo/params, but each fold's training rows are restricted to the most recent
N months before the embargo (N = 3, 6, 9, 12; 'all' = main study). Levels F0/F2b/F3, h = 24/72, both targets.
Output: runs/learning_curve/preds/<tgt>_<lev>_h<h>_m<N>.parquet"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/learning_curve/preds"; OUT.mkdir(parents=True, exist_ok=True); p = C.params()
MONTHS = [3, 6, 9, 12]
for tgt in ["vwc", "logpsi"]:
    df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
    for h in [24, 72]:
        D0 = C.labelled(df, X, tgt, h)
        for lev in ["F0", "F2b", "F3"]:
            D, cols = C.design(D0, site, h, lev, base)
            for N in MONTHS:
                fp = OUT / f"{tgt}_{lev}_h{h}_m{N}.parquet"
                if fp.exists(): continue
                t = time.time(); out = []
                for i in range(len(C.FOLDS) - 1):
                    t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]; end = t0 - pd.Timedelta(hours=C.EMBARGO_H)
                    tr = D[(D.ts + pd.Timedelta(hours=h) < end) & (D.ts >= end - pd.DateOffset(months=N)) & (D.ts.dt.hour % 2 == 0)]
                    te = D[(D.ts >= t0) & (D.ts < t1)]
                    if len(te) == 0 or len(tr) < 500: continue
                    _, dp = C.fit_predict(tr, te, cols, p)
                    P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy(); P["y_pred"] = P.y_now + dp; P["fold"] = i; P["ntrain"] = len(tr); out.append(P)
                P = pd.concat(out); P["target"] = tgt; P["level"] = lev; P["horizon"] = h; P["months"] = N
                P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                e = P.y_pred - P.y_future
                print(f"{time.strftime('%H:%M:%S')} {tgt} {lev} h={h} N={N} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)
