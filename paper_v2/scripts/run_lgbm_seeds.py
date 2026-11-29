"""LightGBM seed sensitivity: identical setup to the ladder, random_state = 1, 2, 3 (row/column subsampling seeds).
Levels F0/F2b/F3, h = 24/72/120. Output: runs/seeds/preds/<tgt>_<lev>_h<h>_s<seed>.parquet"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/seeds/preds"; OUT.mkdir(parents=True, exist_ok=True)
for tgt in ["vwc", "logpsi"]:
    df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
    for h in [24, 72, 120]:
        D0 = C.labelled(df, X, tgt, h)
        for lev in ["F0", "F2b", "F3"]:
            D, cols = C.design(D0, site, h, lev, base)
            for s in [1, 2, 3]:
                fp = OUT / f"{tgt}_{lev}_h{h}_s{s}.parquet"
                if fp.exists(): continue
                p = C.params(); p["random_state"] = s; t = time.time()
                P = C.rolling_origin(D, cols, h, p); P["target"] = tgt; P["level"] = lev; P["horizon"] = h; P["seed"] = s
                P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                e = P.y_pred - P.y_future
                print(f"{time.strftime('%H:%M:%S')} {tgt} {lev} h={h} seed={s} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)
