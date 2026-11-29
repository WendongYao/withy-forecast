"""WP1: how evaluation shortcuts inflate apparent skill (F0 inputs, both targets). Resumable per cell.
S  strict: rolling-origin quarterly blocks, label time < test_start - 120h, 2021-tuned params
L1 random 5-fold split over all rows (shuffled), same params
L2 rolling origin, NO embargo, label may fall inside test block (only issue time < test start)
L3 strict splits but flexible params + early stopping on the TEST block (model selection on test)"""
import sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
from sklearn.model_selection import KFold
OUT = C.ROOT / "paper_v2/runs/leaky_vs_strict"; OUT.mkdir(parents=True, exist_ok=True)
H = [1, 6, 24, 72, 120]
FLEX = dict(C.BASE_PARAMS, learning_rate=0.05, n_estimators=2000, num_leaves=63, min_child_samples=50, reg_lambda=1.0,
            colsample_bytree=0.8, subsample=0.8)

def run(proto, D, cols, h, p):
    preds = []
    if proto == "L1":
        idx = np.arange(len(D))
        for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(idx)):
            tr = D.iloc[a]; tr = tr[tr.ts.dt.hour % 2 == 0]; te = D.iloc[b]
            _, dp = C.fit_predict(tr, te, cols, p)
            P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy(); P["delta_pred"] = dp; P["fold"] = k; preds.append(P)
    else:
        for i in range(len(C.FOLDS) - 1):
            t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
            if proto == "L2":
                tr = D[(D.ts < t0) & (D.ts.dt.hour % 2 == 0)]
            else:
                tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)) & (D.ts.dt.hour % 2 == 0)]
            te = D[(D.ts >= t0) & (D.ts < t1)]
            if len(te) == 0 or len(tr) < 5000: continue
            _, dp = C.fit_predict(tr, te, cols, FLEX if proto == "L3" else p, es_set=te if proto == "L3" else None)
            P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy(); P["delta_pred"] = dp; P["fold"] = i; preds.append(P)
    P = pd.concat(preds, ignore_index=True); P["y_pred"] = P.y_now + P.delta_pred
    if proto == "L1":  # evaluate on the same 2022Q1+ period as the others for comparability
        P = P[P.ts >= C.FOLDS[0]]
    return P

if __name__ == "__main__":
    protos = sys.argv[1].split(",") if len(sys.argv) > 1 else ["S", "L1", "L2", "L3"]
    hs = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else H
    p = C.params()
    for tgt in ["vwc", "logpsi"]:
        todo = [(pr, h) for pr in protos for h in hs if not (OUT / f"{pr}_{tgt}_h{h}.parquet").exists()]
        if not todo: continue
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df)
        base = [c for c in X.columns if c not in ("ts", "sensor")]
        for h in sorted(set(h for _, h in todo)):
            D, cols = C.design(C.labelled(df, X, tgt, h), site, h, "F0", base)
            for pr in [pr for pr, hh in todo if hh == h]:
                t = time.time(); P = run(pr, D, cols, h, p); fp = OUT / f"{pr}_{tgt}_h{h}.parquet"; P.to_parquet(str(fp) + ".tmp", index=False); __import__("os").replace(str(fp) + ".tmp", fp)  # atomic
                e = P.y_pred - P.y_future; print(f"{pr} {tgt} h={h} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)
