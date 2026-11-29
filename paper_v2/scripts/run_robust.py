"""WP7 robustness of the ladder conclusions (LightGBM base).
  emb240   embargo 240 h instead of 120 h
  altcfg   alternative hyper-parameters (hand-picked B_mid config used before Optuna)
  loso     leave-one-sensor-out: train on the other sensors (same temporal folds), test on the held-out sensor
usage: run_robust.py <targets> <levels> <settings> <horizons>"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/robust/preds"; OUT.mkdir(parents=True, exist_ok=True)
ALT = dict(learning_rate=0.03, n_estimators=300, num_leaves=15, min_child_samples=400, reg_lambda=5.0, colsample_bytree=0.8, subsample=0.8)

def run(D, cols, h, p, setting):
    emb = 240 if setting == "emb240" else C.EMBARGO_H; out = []
    for i in range(len(C.FOLDS) - 1):
        t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
        tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=emb)) & (D.ts.dt.hour % 2 == 0)]
        te = D[(D.ts >= t0) & (D.ts < t1)]
        if len(te) == 0 or len(tr) < 5000: continue
        groups = [(None, tr, te)] if setting != "loso" else [(s, tr[tr.sensor != s], te[te.sensor == s]) for s in te.sensor.unique()]
        for s, a, b in groups:
            if len(b) == 0 or len(a) < 3000: continue
            _, dp = C.fit_predict(a, b, cols, p)
            P = b[["ts", "sensor", "y_now", "y_future", "delta"]].copy(); P["delta_pred"] = dp; P["y_pred"] = P.y_now + dp; P["fold"] = i
            out.append(P)
    return pd.concat(out, ignore_index=True)

def main():
    tgts, levels, settings, hs = [x.split(",") for x in sys.argv[1:5]]; hs = [int(h) for h in hs]
    for tgt in tgts:
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
        for h in hs:
            D0 = C.labelled(df, X, tgt, h)
            for lev in levels:
                D, cols = C.design(D0, site, h, lev, base)
                for st in settings:
                    fp = OUT / f"{tgt}_{lev}_{st}_h{h}.parquet"
                    if fp.exists(): continue
                    p = C.params()
                    if st == "altcfg": p.update(ALT)
                    t = time.time(); P = run(D, [c for c in cols if not (st == "loso" and c == "sensor_id")], h, p, st)
                    P["target"] = tgt; P["level"] = lev; P["setting"] = st; P["horizon"] = h
                    P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                    e = P.y_pred - P.y_future
                    print(f"{time.strftime('%H:%M:%S')} {tgt} {lev} {st} h={h} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
