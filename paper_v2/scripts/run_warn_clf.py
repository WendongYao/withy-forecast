"""WP6c dedicated warning classifiers: LightGBM binary P(event at t+h), same folds / features / embargo / 2021-tuned
params as the ladder (objective=binary). Events: suction below T kPa (T=10,20,50) given above T at t; VWC rise >= 0.02.
usage: run_warn_clf.py <events> <levels> <horizons>   events: psi10,psi20,psi50,vwc02"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/warn/preds"; OUT.mkdir(parents=True, exist_ok=True)
EV = {"psi10": ("logpsi", 10), "psi20": ("logpsi", 20), "psi50": ("logpsi", 50), "vwc02": ("vwc", None)}
def main():
    evs, levels, hs = [x.split(",") for x in sys.argv[1:4]]; hs = [int(h) for h in hs]
    p = C.params(); p["objective"] = "binary"
    for tgt in sorted({EV[e][0] for e in evs}):
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
        for h in hs:
            D0 = C.labelled(df, X, tgt, h)
            for lev in levels:
                todo = [e for e in evs if EV[e][0] == tgt and not (OUT / f"{e}_{lev}_h{h}.parquet").exists()]
                if not todo: continue
                D, cols = C.design(D0, site, h, lev, base)
                for e in todo:
                    t = time.time(); T = EV[e][1]
                    if T is None: Dm = D.assign(event=(D.delta >= 0.02).astype(int))
                    else: lt = np.log10(T); Dm = D[D.y_now >= lt].assign(event=lambda d: (d.y_future < lt).astype(int))
                    out = []
                    for i in range(len(C.FOLDS) - 1):
                        t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
                        tr = Dm[(Dm.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)) & (Dm.ts.dt.hour % 2 == 0)]
                        te = Dm[(Dm.ts >= t0) & (Dm.ts < t1)]
                        if len(te) == 0 or len(tr) < 3000 or tr.event.nunique() < 2: continue
                        m = lgb.LGBMClassifier(**p).fit(tr[cols], tr.event, categorical_feature=["sensor_id"])
                        P = te[["ts", "sensor", "y_now", "y_future", "event"]].copy(); P["p"] = m.predict_proba(te[cols])[:, 1]; P["fold"] = i
                        out.append(P)
                    if not out: continue
                    P = pd.concat(out, ignore_index=True); P["ev"] = e; P["level"] = lev; P["horizon"] = h
                    fp = OUT / f"{e}_{lev}_h{h}.parquet"; P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                    print(f"{time.strftime('%H:%M:%S')} {e} {lev} h={h} n={len(P)} events={P.event.sum()} ({time.time()-t:.0f}s)", flush=True)
if __name__ == "__main__":
    main()
