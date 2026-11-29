"""WP4 CPU baselines on the same rolling-origin folds/embargo as the ladder (scored against persistence).
  damped   damped persistence (AR(1) anomaly vs sensor monthly climatology): y = c + b_h (y_now - c), b_h fitted on train
  clim     sensor monthly climatology (training mean)
  ridge    Ridge ARX on the ladder design matrix (same features per forcing level), delta target, median-imputed + standardized
  bucket   conceptual bucket model (VWC): hourly theta_j = theta_{j-1} + a*P_j*(ths-theta)/(ths-thr) - b*D_j*(theta-thr)/(ths-thr)
           - c*max(theta-thfc,0); P = future rain of the forcing level (F0: training mean hourly rain of the month),
           D = future VPD (F0: training monthly mean); params fitted per sensor on train (h=24) by least squares.
           Suction: bucket theta mapped through a per-sensor field retention curve (isotonic logpsi~theta fitted on train).
usage: run_baselines.py <targets> <levels> <models> <horizons>"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
from sklearn.linear_model import Ridge
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import least_squares
OUT = C.ROOT / "paper_v2/runs/baselines/preds"; OUT.mkdir(parents=True, exist_ok=True)

def fold_iter(D, h):
    for i in range(len(C.FOLDS) - 1):
        t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
        tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H))]
        te = D[(D.ts >= t0) & (D.ts < t1)]
        if len(te) and len(tr) >= 5000: yield i, tr, te

def clim_table(tr):
    return tr.assign(m=tr.ts.dt.month).groupby(["sensor", "m"]).y_now.mean()

def pred_clim(tr, te, h):
    c = clim_table(tr); key = pd.MultiIndex.from_arrays([te.sensor, (te.ts + pd.Timedelta(hours=h)).dt.month])
    v = c.reindex(key).to_numpy(); fb = te.sensor.map(tr.groupby("sensor").y_now.mean()).to_numpy()
    return np.where(np.isnan(v), fb, v)

def pred_damped(tr, te, h):
    out = np.full(len(te), np.nan)
    for s in te.sensor.unique():
        a, b = tr[tr.sensor == s], te.sensor.to_numpy() == s
        ca = pred_clim(tr, a, h); cb = pred_clim(tr, te[b], h)
        x = a.y_now.to_numpy() - ca; y = a.y_future.to_numpy() - ca
        beta = float(np.clip((x @ y) / max(x @ x, 1e-12), 0, 1))
        out[b] = cb + beta * (te[b].y_now.to_numpy() - cb)
    return out

def pred_ridge(tr, te, cols):
    Xtr = tr[cols].to_numpy(float); Xte = te[cols].to_numpy(float)
    med = np.nanmedian(Xtr, 0); med = np.where(np.isnan(med), 0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    m = Ridge(alpha=10.0).fit((Xtr - mu) / sd, tr.delta.to_numpy())
    return te.y_now.to_numpy() + m.predict((Xte - mu) / sd)

def forcing_mats(site, idx_ts, h, level, tr_site):
    """hourly future rain P and VPD D (N x h) for issue times idx_ts under a forcing level"""
    pos = site.index.get_indexer(idx_ts); n = len(site)
    J = pos[:, None] + np.arange(1, h + 1)[None, :]; ok = J < n; J = np.clip(J, 0, n - 1)
    if level in ("F0",):
        mon = site.index.month.to_numpy()[J]
        pm = tr_site.groupby(tr_site.index.month).rain_obs.mean(); dm = tr_site.groupby(tr_site.index.month).era5_vpd_kpa.mean()
        P = pm.reindex(range(1, 13)).fillna(pm.mean()).to_numpy()[mon - 1]; Dv = dm.reindex(range(1, 13)).fillna(dm.mean()).to_numpy()[mon - 1]
    elif level == "F2b":   # GEFS ensemble-mean forecast available at issue time
        M = pd.read_parquet(C.ROOT / "paper_v2/data/gefs_issue_matrix.parquet").set_index("ts").reindex(idx_ts)
        P = np.nan_to_num(M[[f"rain_f{j}" for j in range(1, h + 1)]].to_numpy()); Dv = np.nan_to_num(M[[f"vpd_f{j}" for j in range(1, h + 1)]].to_numpy())
        return P, Dv
    else:
        rain = {"F1": None, "F2": "era5_rain_mm_h", "F3": "rain_obs"}[level]
        Dv = site.era5_vpd_kpa.to_numpy()[J]
        if rain is None:
            pm = tr_site.groupby(tr_site.index.month).rain_obs.mean(); P = pm.reindex(range(1, 13)).fillna(pm.mean()).to_numpy()[site.index.month.to_numpy()[J] - 1]
        else:
            P = site[rain].fillna(0).to_numpy()[J]
    P = np.where(ok, P, 0); Dv = np.where(ok, np.nan_to_num(Dv), 0)
    return P, Dv

def bucket_sim(th0, P, Dv, p, ths, thr):
    a, b, c, thfc = p; th = th0.copy(); rng = max(ths - thr, 1e-3)
    for j in range(P.shape[1]):
        th = th + a * P[:, j] * np.clip((ths - th) / rng, 0, 1) - b * Dv[:, j] * np.clip((th - thr) / rng, 0, 1) - c * np.maximum(th - thfc, 0)
        th = np.minimum(th, np.maximum(ths, th0))   # no hard dry-end clip (drought can exceed training range)
    return th

def pred_bucket(tr, te, h, level, site, tgt, vwc_tr, vwc_te):
    out = np.full(len(te), np.nan); tr_site = site[site.index < tr.ts.max()]
    for s in te.sensor.unique():
        a = vwc_tr[vwc_tr.sensor == s].dropna(subset=["bk_vnow", "bk_vfut24"]); b = (te.sensor == s).to_numpy()
        if len(a) < 500: continue
        ths, thr = a.bk_vnow.quantile(0.995), max(a.bk_vnow.min() - 0.05, 0.0)
        smp = a.sample(min(4000, len(a)), random_state=0)
        P, Dv = forcing_mats(site, smp.ts, 24, level, tr_site)
        f = lambda p: bucket_sim(smp.bk_vnow.to_numpy(), P, Dv, p, ths, thr) - smp.bk_vfut24.to_numpy()
        fit = least_squares(f, x0=[0.002, 0.0005, 0.002, ths - 0.01], bounds=([0, 0, 0, thr], [0.05, 0.02, 0.2, ths]), x_scale=[0.001, 0.0005, 0.01, 0.05])
        tb = te[b]; P2, D2 = forcing_mats(site, tb.ts, h, level, tr_site)
        th0 = vwc_te.loc[tb.index, "bk_vnow"].to_numpy()
        thh = bucket_sim(np.nan_to_num(th0, nan=np.nanmean(th0)), P2, D2, fit.x, ths, thr)
        if tgt == "vwc":
            out[b] = np.where(np.isnan(th0), np.nan, thh)
        else:  # map through field retention curve fitted on training pairs (decreasing)
            pr = vwc_tr[(vwc_tr.sensor == s)].dropna(subset=["bk_vnow", "y_now"])
            iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(pr.bk_vnow, pr.y_now)
            # anchor on current suction: shift so that mapped(theta_now) == y_now
            out[b] = tb.y_now.to_numpy() + (iso.predict(thh) - iso.predict(np.nan_to_num(th0, nan=np.nanmean(th0))))
    return out

def main():
    tgts, levels, models, hs = [x.split(",") for x in sys.argv[1:5]]; hs = [int(h) for h in hs]
    for tgt in tgts:
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df)
        base = [c for c in X.columns if c not in ("ts", "sensor")]
        vv = df[["sensor", "ts", "vwc"]].sort_values(["sensor", "ts"]).copy()
        vv["bk_vfut24"] = vv.groupby("sensor").vwc.shift(-24); vv = vv.rename(columns={"vwc": "bk_vnow"})
        for h in hs:
            D0 = C.labelled(df, X, tgt, h).merge(vv, on=["sensor", "ts"], how="left")
            for lev in levels:
                for m in models:
                    if m in ("damped", "clim") and lev != "F0": continue  # forcing-free models: one level only
                    fp = OUT / f"{tgt}_{lev}_{m}_h{h}.parquet"
                    if fp.exists(): continue
                    t = time.time(); D, cols = C.design(D0, site, h, lev, base); out = []
                    for i, tr, te in fold_iter(D, h):
                        trs = tr[tr.ts.dt.hour % 2 == 0]
                        if m == "clim": yp = pred_clim(trs, te, h)
                        elif m == "damped": yp = pred_damped(trs, te, h)
                        elif m == "ridge": yp = pred_ridge(trs, te, cols)
                        elif m == "bucket": yp = pred_bucket(trs, te, h, lev, site, tgt, trs, te)
                        P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy(); P["y_pred"] = yp; P["delta_pred"] = yp - P.y_now; P["fold"] = i
                        out.append(P)
                    P = pd.concat(out, ignore_index=True); P["target"] = tgt; P["level"] = lev; P["model"] = m; P["horizon"] = h
                    P.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                    g = P.dropna(subset=["y_pred"]); e = g.y_pred - g.y_future
                    print(f"{time.strftime('%H:%M:%S')} {tgt} {lev} {m} h={h} skill={1-np.sqrt((e**2).mean()/(g.delta**2).mean()):+.3f} cov={len(g)/len(P):.2f} ({time.time()-t:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
