"""WP7 interpretability: exact TreeSHAP contributions (LightGBM pred_contrib) of the ladder model, grouped by
feature family, mean |contribution| on each test block, per target / forcing level / horizon."""
import sys, pathlib as pl, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/results"
def group(c):
    if c.startswith(("obsrain_", "era5rain_", "gefsrain_")): return "future rain"
    if c.startswith("fut_"): return "future evaporative demand"
    if c.startswith(("rain_past", "api_", "hours_since_rain", "rain_is_disagg", "rain_rt_flag", "era5_rain_past")): return "past rain"
    if c.startswith(("vwc_", "logpsi_", "psi_")): return "soil state & history"
    if c.startswith(("temp_", "ec_", "soiltemp_")): return "soil temperature / EC"
    if c.startswith("era5_"): return "past atmosphere (ERA5)"
    if c.startswith(("doy_", "hour_")): return "calendar"
    if c == "sensor_id": return "sensor"
    return "other"
rows = []
for tgt in ["vwc", "logpsi"]:
    df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
    for h in [6, 24, 72, 120]:
        D0 = C.labelled(df, X, tgt, h)
        for lev in ["F0", "F2", "F3"]:
            D, cols = C.design(D0, site, h, lev, base); p = C.params()
            for i in range(len(C.FOLDS) - 1):
                t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
                tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)) & (D.ts.dt.hour % 2 == 0)]
                te = D[(D.ts >= t0) & (D.ts < t1)]
                if len(te) == 0 or len(tr) < 5000: continue
                m = lgb.LGBMRegressor(**p).fit(tr[cols], tr.delta, categorical_feature=["sensor_id"])
                ctb = m.booster_.predict(te[cols], pred_contrib=True)[:, :-1]
                g = pd.DataFrame(np.abs(ctb), columns=cols).T.groupby(group).sum().T.mean()
                for k, v in g.items(): rows.append(dict(target=tgt, horizon=h, level=lev, fold=i, group=k, mean_abs_contrib=v, n=len(te)))
            print(tgt, h, lev, flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "wp7_shap_groups.csv", index=False)
S = R.groupby(["target", "level", "horizon", "group"]).apply(lambda x: np.average(x.mean_abs_contrib, weights=x.n)).unstack("group")
S = S.div(S.sum(1), axis=0); S.round(3).to_csv(OUT / "wp7_shap_share.csv"); print(S.round(2).to_string())
