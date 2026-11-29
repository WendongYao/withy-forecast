"""WP2 forcing ladder v2 (dataset_v3, Optuna-2021 params). Resumable per (target, level, horizon) cell.
usage: run_ladder_v2.py <levels comma> <horizons comma> [outdir_name]
levels: F0,F1,F2,F3 or degraded F3:<shift|noise|bias|miss>:<val>"""
import sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
levels = sys.argv[1].split(","); hs = [int(x) for x in sys.argv[2].split(",")]
OUT = C.ROOT / "paper_v2/runs" / (sys.argv[3] if len(sys.argv) > 3 else "ladder_v2"); (OUT / "preds").mkdir(parents=True, exist_ok=True)
p = C.params()
tag = lambda l: l.replace(":", "_")
for tgt in ["vwc", "logpsi"]:
    todo = [(l, h) for l in levels for h in hs if not (OUT / "preds" / f"{tgt}_{tag(l)}_h{h}.parquet").exists()]
    if not todo: continue
    df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df)
    base = [c for c in X.columns if c not in ("ts", "sensor")]
    for h in sorted(set(h for _, h in todo)):
        D0 = C.labelled(df, X, tgt, h)
        for l in [l for l, hh in todo if hh == h]:
            t = time.time(); D, cols = C.design(D0, site, h, l, base)
            P = C.rolling_origin(D, cols, h, p); P["target"] = tgt; P["level"] = l; P["horizon"] = h
            fp = OUT / "preds" / f"{tgt}_{tag(l)}_h{h}.parquet"; P.to_parquet(str(fp) + ".tmp", index=False); __import__("os").replace(str(fp) + ".tmp", fp)  # atomic
            e = P.y_pred - P.y_future
            print(f"{tgt} {l} h={h} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)
