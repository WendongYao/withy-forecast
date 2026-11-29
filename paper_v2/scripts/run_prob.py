"""WP5 probabilistic forecasts. Per fold: quantile LightGBM on delta fitted on the training window minus its last
90 days; that last block (h-hour gap) is the calibration set for split-CQR (Romano et al. 2019); test block untouched.
ACI (Gibbs & Candes 2021) per sensor stream with delayed feedback: the miscoverage of issue time t is only used
from t+h onward (label known). Outputs per row: quantiles, CQR 80/90% intervals, ACI 90% interval.
usage: run_prob.py <targets> <levels> <horizons>"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/prob/preds"; OUT.mkdir(parents=True, exist_ok=True)
QS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]; GAMMA = 0.005

def qfit(tr, te, cols, p, q):
    r = dict(p); r.update(objective="quantile", alpha=q)
    return lgb.LGBMRegressor(**r).fit(tr[cols], tr.delta, categorical_feature=["sensor_id"]).predict(te[cols])

def cqr(lo_c, hi_c, y_c, alpha):
    E = np.maximum(lo_c - y_c, y_c - hi_c); n = len(E)
    return np.quantile(E, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))

def aci(P, E, h, alpha=0.1):
    """Adaptive conformal per sensor stream with delayed feedback. Interval = [q05 - c(a_t), q95 + c(a_t)],
    c(a) = (1-a) quantile of calibration conformity scores E; a_t updated only with outcomes already observed."""
    Es = np.sort(E); lo = np.full(len(P), np.nan); hi = np.full(len(P), np.nan)
    q05 = P["q0.05"].to_numpy(); q95 = P["q0.95"].to_numpy(); y = P.y_future.to_numpy(); ts = P.ts.to_numpy()
    for s in P.sensor.unique():
        idx = np.where(P.sensor.to_numpy() == s)[0]; idx = idx[np.argsort(ts[idx])]
        a = alpha; pend = []; head = 0
        for i in idx:
            while head < len(pend) and pend[head][0] <= ts[i]:
                a += GAMMA * (alpha - pend[head][1]); head += 1
            c = np.quantile(Es, 1 - float(np.clip(a, 0.001, 0.999)))
            lo[i], hi[i] = q05[i] - c, q95[i] + c
            pend.append((ts[i] + np.timedelta64(h, "h"), float(not (lo[i] <= y[i] <= hi[i]))))
    return lo, hi

def main():
    tgts, levels, hs = [x.split(",") for x in sys.argv[1:4]]; hs = [int(h) for h in hs]; p = C.params()
    for tgt in tgts:
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
        for h in hs:
            D0 = C.labelled(df, X, tgt, h)
            for lev in levels:
                fp = OUT / f"{tgt}_{lev}_h{h}.parquet"
                if fp.exists(): continue
                t = time.time(); D, cols = C.design(D0, site, h, lev, base); out = []
                for i in range(len(C.FOLDS) - 1):
                    t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
                    tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)) & (D.ts.dt.hour % 2 == 0)]
                    te = D[(D.ts >= t0) & (D.ts < t1)]
                    if len(te) == 0 or len(tr) < 5000: continue
                    tend = tr.ts.max(); cal = tr[tr.ts > tend - pd.Timedelta(days=90)]
                    trp = tr[tr.ts + pd.Timedelta(hours=h) <= tend - pd.Timedelta(days=90)]
                    Qc = {q: qfit(trp, cal, cols, p, q) for q in QS}; Qt = {q: qfit(trp, te, cols, p, q) for q in QS}
                    P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy(); P["fold"] = i
                    for q in QS: P[f"q{q}"] = P.y_now + np.sort(np.stack([Qt[k] for k in QS], 1), 1)[:, QS.index(q)]
                    yc = cal.delta.to_numpy(); Qcs = np.sort(np.stack([Qc[k] for k in QS], 1), 1)
                    for a, (ql, qh) in {0.2: (0.1, 0.9), 0.1: (0.05, 0.95)}.items():
                        c = cqr(Qcs[:, QS.index(ql)], Qcs[:, QS.index(qh)], yc, a)
                        P[f"cqr{int((1-a)*100)}_lo"] = P[f"q{ql}"] - c; P[f"cqr{int((1-a)*100)}_hi"] = P[f"q{qh}"] + c
                    E = np.maximum(Qcs[:, QS.index(0.05)] - yc, yc - Qcs[:, QS.index(0.95)])
                    P = P.reset_index(drop=True); lo, hi = aci(P, E, h); P["aci90_lo"], P["aci90_hi"] = lo, hi
                    out.append(P)
                P = pd.concat(out, ignore_index=True); P["target"] = tgt; P["level"] = lev; P["horizon"] = h
                P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                cov = lambda a, b: ((P.y_future >= P[a]) & (P.y_future <= P[b])).mean()
                print(f"{time.strftime('%H:%M:%S')} {tgt} {lev} h={h} raw90={cov('q0.05','q0.95'):.3f} cqr90={cov('cqr90_lo','cqr90_hi'):.3f} "
                      f"aci90={cov('aci90_lo','aci90_hi'):.3f} cqr80={cov('cqr80_lo','cqr80_hi'):.3f} ({time.time()-t:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
