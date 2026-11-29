"""WP3: persistence-anchored variants (same folds/features/params as WP2 ladder).
variants (joined by '+'):
  base    plain delta LightGBM (= WP2)
  mono    monotone constraint on future-rain features (+1 for VWC, -1 for log-suction)
  shrink  delta_pred * alpha, alpha = <d, d_hat>/<d_hat, d_hat> clipped [0,1], fitted on the last 90 days of each
          training window (model refit on the earlier part, h-hour gap) -- no test information used
  hurdle  E[delta] = P(|delta|>tau) * m(x), m trained only on changing rows (tau: VWC 0.002, logpsi 0.02)
  censor  (logpsi) E[y] = P(y_fut<1.0)*floor_s + (1-P)*(y_now + m(x)), m trained on uncensored futures,
          floor_s = mean training logpsi of sensor s when censored
usage: run_wp3.py <targets> <levels> <variants> <horizons> ; resumable, atomic writes"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/wp3/preds"; OUT.mkdir(parents=True, exist_ok=True)
TAU = {"vwc": 0.002, "logpsi": 0.02}
CENS = 1.0

def mono_vec(cols, tgt):
    s = 1 if tgt == "vwc" else -1
    return [s if ("rain_fut" in c or "rain_futmax" in c or "rain_futwsum" in c) else 0 for c in cols]

def reg(p, cols, tgt, flags):
    q = dict(p)
    if "mono" in flags: q["monotone_constraints"] = mono_vec(cols, tgt); q["monotone_constraints_method"] = "advanced"
    return lgb.LGBMRegressor(**q)

def clf(p):
    q = dict(p); q["objective"] = "binary"; return lgb.LGBMClassifier(**q)

def delta_model(tr, te, cols, p, tgt, flags):
    X, Xt = tr[cols], te[cols]
    if "censor" in flags and tgt == "logpsi":
        cz = (tr.y_future < CENS).astype(int)
        floor = tr[tr.y_future < CENS].groupby("sensor").y_future.mean()
        pc = clf(p).fit(X, cz, categorical_feature=["sensor_id"]).predict_proba(Xt)[:, 1] if cz.nunique() > 1 else np.zeros(len(te))
        un = tr[tr.y_future >= CENS]
        m = reg(p, cols, tgt, flags).fit(un[cols], un.delta, categorical_feature=["sensor_id"]).predict(Xt)
        fl = te.sensor.map(floor).fillna(tr[tr.y_future < CENS].y_future.mean()).to_numpy()
        ey = pc * fl + (1 - pc) * (te.y_now.to_numpy() + m)
        return ey - te.y_now.to_numpy()
    if "hurdle" in flags:
        ch = (tr.delta.abs() > TAU[tgt]).astype(int)
        pc = clf(p).fit(X, ch, categorical_feature=["sensor_id"]).predict_proba(Xt)[:, 1]
        trc = tr[ch == 1]
        m = reg(p, cols, tgt, flags).fit(trc[cols], trc.delta, categorical_feature=["sensor_id"]).predict(Xt)
        return pc * m
    return reg(p, cols, tgt, flags).fit(X, tr.delta, categorical_feature=["sensor_id"]).predict(Xt)

def predict(tr, te, cols, p, tgt, flags, h):
    dp = delta_model(tr, te, cols, p, tgt, flags)
    if "shrink" in flags:
        tend = tr.ts.max(); cal = tr[tr.ts > tend - pd.Timedelta(days=90)]
        tra = tr[tr.ts + pd.Timedelta(hours=h) <= tend - pd.Timedelta(days=90)]
        dc = delta_model(tra, cal, cols, p, tgt, [f for f in flags if f != "shrink"])
        a = float(np.clip((cal.delta.to_numpy() @ dc) / max(dc @ dc, 1e-12), 0, 1))
        return dp * a, a
    return dp, np.nan

def main():
    tgts, levels, variants, hs = [x.split(",") for x in sys.argv[1:5]]; hs = [int(h) for h in hs]
    p = C.params()
    for tgt in tgts:
        vlist = [v for v in variants if not ("censor" in v and tgt == "vwc")]
        todo = [(l, v, h) for l in levels for v in vlist for h in hs if not (OUT / f"{tgt}_{l}_{v}_h{h}.parquet").exists()]
        if not todo: continue
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df)
        base = [c for c in X.columns if c not in ("ts", "sensor")]
        for h in sorted({h for _, _, h in todo}):
            D0 = C.labelled(df, X, tgt, h)
            for l in sorted({l for l, _, hh in todo if hh == h}):
                D, cols = C.design(D0, site, h, l, base)
                for v in [v for ll, v, hh in todo if hh == h and ll == l]:
                    t = time.time(); flags = v.split("+"); out = []
                    for i in range(len(C.FOLDS) - 1):
                        t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
                        tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)) & (D.ts.dt.hour % 2 == 0)]
                        te = D[(D.ts >= t0) & (D.ts < t1)]
                        if len(te) == 0 or len(tr) < 5000: continue
                        dp, a = predict(tr, te, cols, p, tgt, flags, h)
                        P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy()
                        P["delta_pred"] = dp; P["y_pred"] = P.y_now + dp; P["fold"] = i; P["alpha"] = a
                        out.append(P)
                    P = pd.concat(out, ignore_index=True); P["target"] = tgt; P["level"] = l; P["variant"] = v; P["horizon"] = h
                    fp = OUT / f"{tgt}_{l}_{v}_h{h}.parquet"; P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                    e = P.y_pred - P.y_future
                    print(f"{time.strftime('%H:%M:%S')} {tgt} {l} {v} h={h} skill={1-np.sqrt((e**2).mean()/(P.delta**2).mean()):+.3f} ({time.time()-t:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
