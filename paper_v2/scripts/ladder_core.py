"""paper_v2 core (v2 pipeline, dataset_v5: UTC, end-labelled rain; past rain from the real-time-causal series rain_rt). Shared by tuning, leaky-vs-strict, forcing ladder, degradation.
Leakage rules: trailing-only state features; exact-timestamp labels on a regular hourly grid (asserted);
training rows need t + h < test_start - embargo; fixed hyper-parameters chosen on 2021 only."""
import os, pathlib as pl, json, numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
try:  # Windows: opt out of EcoQoS efficiency mode for headless (SSH/WMI-launched) runs; no-op elsewhere
    import sys as _s; _s.path.insert(0, str(pl.Path(__file__).parent)); import nothrottle; nothrottle.disable_throttling()
except Exception:
    pass
ROOT = pl.Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_v2/data/dataset_v5.parquet"
EMBARGO_H = 120
HORIZONS = [1, 6, 12, 24, 48, 72, 120]
FOLDS = pd.date_range("2022-01-01", "2023-10-01", freq="QS")  # sensors end 2023-08
BASE_PARAMS = dict(objective="regression", n_jobs=int(os.environ.get("N_JOBS", 2)), verbose=-1, subsample_freq=1)
DEFAULT_TUNED = dict(learning_rate=0.03, n_estimators=300, num_leaves=15, min_child_samples=400, reg_lambda=5.0,
                     colsample_bytree=0.8, subsample=0.8)

def load(target=None):
    df = pd.read_parquet(DATA)
    if target == "logpsi":  # suction QC: sensors failing the dropout rule are excluded from train AND eval
        df.loc[df.psi_eval_ok == 0, "logpsi"] = np.nan
    return df

def params(tag="tuned"):
    p = dict(BASE_PARAMS); p.update(DEFAULT_TUNED)
    f = ROOT / "paper_v2/runs/optuna_selected.json"
    if tag == "tuned" and f.exists():
        p.update(json.load(open(f))["params"])
    return p

def state_features(df):
    out = []
    for sid, g in df.groupby("sensor"):
        g = g.sort_values("ts").set_index("ts")
        F = pd.DataFrame(index=g.index)
        for v in ["vwc", "logpsi"]:
            x = g[v]
            F[f"{v}_now"] = x
            for L in [1, 3, 6, 12, 24, 48, 72, 168]:
                F[f"{v}_chg{L}h"] = x - x.shift(L)
            for W in [6, 24, 72, 168]:
                F[f"{v}_mean{W}h"] = x.rolling(W, min_periods=max(1, W // 3)).mean()
            F[f"{v}_std24h"] = x.rolling(24, min_periods=8).std()
            F[f"{v}_max720h"] = x.rolling(720, min_periods=24).max()
            F[f"{v}_min720h"] = x.rolling(720, min_periods=24).min()
        F["psi_wet_censored_now"] = g["psi_wet_censored"]
        F["psi_dry_plateau_now"] = g["psi_dry_plateau"]
        for c in ["temp_5te", "ec", "temp_t21", "soiltemp_0_2m", "soiltemp_1_0m", "soiltemp_2_0m"]:
            F[f"{c}_now"] = g[c]; F[f"{c}_mean24h"] = g[c].rolling(24, min_periods=8).mean()
        r = g["rain_rt"].fillna(0)   # real-time causal past rain (v5); rain_obs only as F3 future oracle
        for k in [1, 3, 6, 12, 24, 48, 72, 168, 336]:
            F[f"rain_past{k}h"] = r.rolling(k, min_periods=1).sum()
        for hl in [6, 24, 72, 168]:
            F[f"api_hl{hl}h"] = r.ewm(halflife=hl, adjust=False).mean()
        wet = (r > 0.2).astype(int); grp = wet.cumsum()
        F["hours_since_rain"] = wet.groupby(grp).cumcount().where(grp > 0, 999).clip(upper=720)
        F["rain_rt_flag_past24h"] = g["rain_rt_flag"].rolling(24, min_periods=1).max()
        F["era5_t2m_mean24h"] = g["era5_t2m_c"].rolling(24, min_periods=8).mean()
        F["era5_vpd_mean24h"] = g["era5_vpd_kpa"].rolling(24, min_periods=8).mean()
        F["era5_vpd_mean168h"] = g["era5_vpd_kpa"].rolling(168, min_periods=48).mean()
        F["era5_ssrd_sum24h"] = g["era5_ssrd_wm2"].rolling(24, min_periods=8).sum()
        F["era5_rain_past24h"] = g["era5_rain_mm_h"].fillna(0).rolling(24, min_periods=1).sum()
        F["era5_rain_past168h"] = g["era5_rain_mm_h"].fillna(0).rolling(168, min_periods=1).sum()
        F["era5_swvl1_now"] = g["era5_swvl1"]
        doy, hr = g.index.dayofyear, g.index.hour
        F["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); F["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        F["hour_sin"] = np.sin(2 * np.pi * hr / 24); F["hour_cos"] = np.cos(2 * np.pi * hr / 24)
        F["sensor_id"] = int(sid[-1]); F["sensor"] = sid
        out.append(F.reset_index())
    return pd.concat(out, ignore_index=True)

def fut_rain_feats(series, h, prefix):
    s = series.fillna(0).astype("float64"); cs = s.cumsum(); arr = s.to_numpy()  # float64: avoid float32 cumsum round-off
    F = pd.DataFrame(index=series.index)
    for k in [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 336]:   # windows > 120 h only used by the long-horizon extension
        if k <= h: F[f"{prefix}_fut{k}h"] = cs.shift(-k) - cs
    F[f"{prefix}_futmax"] = s[::-1].rolling(h, min_periods=1).max()[::-1].shift(-1)
    w = np.zeros(len(s))
    for j in range(1, h + 1):
        w += np.r_[arr[j:], np.full(j, np.nan)] * (h - j + 1) / h
    F[f"{prefix}_futwsum"] = w
    return F

def fut_met_feats(site, h):
    F = pd.DataFrame(index=site.index)
    for c, agg in [("era5_t2m_c", "mean"), ("era5_vpd_kpa", "mean"), ("era5_ssrd_wm2", "sum")]:
        r = site[c][::-1].rolling(h, min_periods=1)
        F[f"fut_{c}_{agg}"] = (r.mean() if agg == "mean" else r.sum())[::-1].shift(-1)
    return F

def degrade(rain, kind, val, seed=0):
    """forecast-like perturbation of the observed rain series (applied identically in train and test)"""
    rng = np.random.default_rng(seed)
    days = rain.index.floor("D"); ud = days.unique()
    if kind == "shift":   # timing error: +-val hours, random sign per calendar day of the rain
        sign = pd.Series(rng.choice([-1, 1], size=len(ud)), index=ud).reindex(days).to_numpy()
        a = rain.to_numpy(); out = np.zeros_like(a); idx = np.arange(len(a)) + sign * int(val)
        ok = (idx >= 0) & (idx < len(a)); np.add.at(out, idx[ok], a[ok])
        return pd.Series(out, index=rain.index)
    if kind == "noise":   # multiplicative lognormal error per rain-day, median-unbiased, sigma=val
        f = pd.Series(np.exp(rng.normal(0, val, len(ud))), index=ud).reindex(days).to_numpy()
        return rain * f
    if kind == "bias":
        return rain * float(val)
    if kind == "miss":    # a fraction val of rain-days set to zero
        keep = pd.Series(rng.random(len(ud)) >= val, index=ud).reindex(days).to_numpy()
        return rain.where(keep, 0.0)
    raise ValueError(kind)


_GEFS = {}
def gefs_future(site, h):
    """F2b: GEFS ensemble-mean forecast available at issue time (see gefs_features.py; h > 120 uses the
    long-lead matrix built by gefs_features_long.py, leads to 384 h)"""
    key = "long" if h > 120 else "main"
    if key not in _GEFS:
        f = "gefs_issue_matrix_long.parquet" if key == "long" else "gefs_issue_matrix.parquet"
        _GEFS[key] = pd.read_parquet(ROOT / "paper_v2/data" / f).set_index("ts")
    M = _GEFS[key].reindex(site.index)
    R = M[[f"rain_f{j}" for j in range(1, h + 1)]].to_numpy()
    F = pd.DataFrame(index=site.index); cs = np.cumsum(R, axis=1)
    for k in [1, 3, 6, 12, 24, 48, 72, 120, 168, 240, 336]:
        if k <= h: F[f"gefsrain_fut{k}h"] = cs[:, k - 1]
    F["gefsrain_futmax"] = R.max(axis=1)
    F["gefsrain_futwsum"] = (R * ((h - np.arange(h)) / h)[None, :]).sum(axis=1)
    F.loc[np.isnan(R).any(axis=1), [c for c in F.columns]] = np.nan
    F["fut_gefs_t2m_mean"] = M[[f"t2m_f{j}" for j in range(1, h + 1)]].mean(axis=1).to_numpy()
    F["fut_gefs_vpd_mean"] = M[[f"vpd_f{j}" for j in range(1, h + 1)]].mean(axis=1).to_numpy()
    F["fut_gefs_ssrd_sum"] = M[[f"ssrd_f{j}" for j in range(1, h + 1)]].sum(axis=1, min_count=h).to_numpy()
    return F

_GENS = None
def gefs_ens_future(site, h):
    """F2e extra: GEFS 31-member spread / exceedance-probability features for windows k <= h (see gefs_members_features.py)"""
    global _GENS
    if _GENS is None:
        _GENS = pd.read_parquet(ROOT / "paper_v2/data/gefs_ens_matrix.parquet").set_index("ts")
    M = _GENS.reindex(site.index)
    return M[[c for c in M.columns if int(c.split("_k")[1]) <= h]]

def level_future(site, h, level):
    """level spec: F0 | F1 (future ERA5 met only) | F2 (ERA5 future rain + met) | F3 (obs future rain + met)
    | F3:<kind>:<val> (degraded obs future rain + met)"""
    if level == "F0": return None
    met = fut_met_feats(site, h)
    if level == "F1": return met
    if level == "F2b": return gefs_future(site, h)
    if level == "F2e": return gefs_future(site, h).join(gefs_ens_future(site, h))
    if level == "F2": return fut_rain_feats(site["era5_rain_mm_h"], h, "era5rain").join(met)
    if level == "F3": return fut_rain_feats(site["rain_obs"], h, "obsrain").join(met)
    _, kind, val = level.split(":")
    return fut_rain_feats(degrade(site["rain_obs"], kind, float(val)), h, "obsrain").join(met)

def excluded(level, c):
    return level in ("F0", "F2b", "F2e") and c.startswith("era5_")   # F0/F2b = operationally available data only (ERA5 has ~5-day latency)

def labelled(df, X, tgt, h):
    ds = df.sort_values(["sensor", "ts"])
    assert (ds.groupby("sensor").ts.diff().dropna() == pd.Timedelta(hours=1)).all(), "grid not hourly"
    lab = pd.DataFrame({"sensor": ds.sensor.values, "ts": ds.ts.values, "y_now": ds[tgt].values,
                        "y_future": ds.groupby("sensor")[tgt].shift(-h).values})
    chk = ds.set_index(["sensor", "ts"])[tgt]
    smp = lab.dropna().sample(min(2000, lab.dropna().shape[0]), random_state=0)
    ref = chk.reindex(pd.MultiIndex.from_arrays([smp.sensor, smp.ts + pd.Timedelta(hours=h)]))
    assert np.allclose(smp.y_future.values, ref.values), "label audit failed"
    D = X.merge(lab, on=["sensor", "ts"])
    D = D[D.y_now.notna() & D.y_future.notna()].copy(); D["delta"] = D.y_future - D.y_now
    return D

def design(D, site, h, level, base_cols):
    fut = level_future(site, h, level)
    cols = [c for c in base_cols if not excluded(level, c)]
    if fut is not None:
        D = D.merge(fut, left_on="ts", right_index=True, how="left"); cols += list(fut.columns)
    return D, cols

def fit_predict(tr, te, cols, p, es_set=None):
    m = lgb.LGBMRegressor(**p)
    kw = {}
    if es_set is not None:
        kw = dict(eval_set=[(es_set[cols], es_set["delta"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    m.fit(tr[cols], tr["delta"], categorical_feature=["sensor_id"] if "sensor_id" in cols else "auto", **kw)
    return m, m.predict(te[cols])

def rolling_origin(D, cols, h, p, sub=2):
    preds = []
    for i in range(len(FOLDS) - 1):
        t0, t1 = FOLDS[i], FOLDS[i + 1]
        tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=EMBARGO_H)) & (D.ts.dt.hour % sub == 0)]
        te = D[(D.ts >= t0) & (D.ts < t1)]
        if len(te) == 0 or len(tr) < 5000: continue
        _, dp = fit_predict(tr, te, cols, p)
        P = te[["ts", "sensor", "y_now", "y_future", "delta"]].copy()
        P["delta_pred"] = dp; P["y_pred"] = P.y_now + dp; P["fold"] = i
        preds.append(P)
    return pd.concat(preds, ignore_index=True)
