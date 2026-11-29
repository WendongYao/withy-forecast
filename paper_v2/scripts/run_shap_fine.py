"""WP7b feature-level TreeSHAP for future-forcing features (LightGBM pred_contrib), F2b/F3, both targets,
h = 24/72/120. Writes results/wp7_shap_features.csv, wp7_shap_family_by_h.csv and fig9_shap.png."""
import sys, re, pathlib as pl, numpy as np, pandas as pd, lightgbm as lgb, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/results"
def family(c):
    if re.match(r"^(obsrain|era5rain|gefsrain)_", c): return "future rain"
    if c.startswith("fut_"): return "future evaporative demand"
    if c.startswith(("rain_past", "api_", "hours_since_rain", "rain_is_disagg", "rain_rt_flag", "era5_rain_past")): return "past rain"
    if c.startswith(("vwc_", "logpsi_", "psi_")): return "soil state & history"
    if c.startswith(("temp_", "ec_", "soiltemp_")): return "soil temperature / EC"
    if c.startswith("era5_"): return "past atmosphere (ERA5)"
    if c.startswith(("doy_", "hour_")): return "calendar"
    return "sensor"
def ftype(c):
    m = re.match(r"^(?:obsrain|era5rain|gefsrain)_fut(\d+)h$", c)
    if m: return f"rain total (t, t+{m.group(1)}h]"
    if c.endswith("_futmax"): return "max hourly rain in window"
    if c.endswith("_futwsum"): return "time-weighted rain (early > late)"
    return c
rows, fam, dep = [], [], {}
for tgt in ["vwc", "logpsi"]:
    df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df); base = [c for c in X.columns if c not in ("ts", "sensor")]
    for h in [24, 72, 120]:
        D0 = C.labelled(df, X, tgt, h)
        for lev in ["F2b", "F3"]:
            D, cols = C.design(D0, site, h, lev, base); p = C.params(); acc = []; dd = []
            for i in range(len(C.FOLDS) - 1):
                t0, t1 = C.FOLDS[i], C.FOLDS[i + 1]
                tr = D[(D.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)) & (D.ts.dt.hour % 2 == 0)]; te = D[(D.ts >= t0) & (D.ts < t1)]
                if len(te) == 0 or len(tr) < 5000: continue
                m = lgb.LGBMRegressor(**p).fit(tr[cols], tr.delta, categorical_feature=["sensor_id"])
                ct = pd.DataFrame(m.booster_.predict(te[cols], pred_contrib=True)[:, :-1], columns=cols, index=te.index); acc.append(ct.abs())
                tot = [c for c in cols if re.match(rf"^(obsrain|gefsrain)_fut{h}h$", c)]
                if tot: dd.append(pd.DataFrame({"rain": te[tot[0]], "contrib": ct[tot[0]], "state": te.y_now}))
            A = pd.concat(acc); mean_abs = A.mean(); tot_all = mean_abs.sum()
            for c, v in mean_abs.items():
                rows.append(dict(target=tgt, level=lev, horizon=h, feature=c, family=family(c), type=ftype(c) if family(c) == "future rain" else "", share=v / tot_all))
            if dd: dep[(tgt, lev, h)] = pd.concat(dd).sample(min(6000, sum(len(x) for x in dd)), random_state=0)
            print(tgt, h, lev, flush=True)
F = pd.DataFrame(rows); F.to_csv(OUT / "wp7_shap_features.csv", index=False)
FR = F[F.family == "future rain"].groupby(["target", "level", "horizon", "type"]).share.sum().unstack("type").fillna(0)
FR.round(4).to_csv(OUT / "wp7_shap_futurerain_types.csv"); pd.set_option("display.width", 250); print(FR.round(3).to_string())
FB = F.groupby(["target", "level", "horizon", "family"]).share.sum().unstack("family"); FB.round(4).to_csv(OUT / "wp7_shap_family_by_h.csv")
# figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
cols_f = {"future rain": "#104281", "past rain": "#6da7ec", "soil state & history": "#888888", "future evaporative demand": "#eda100", "calendar": "#e87ba4", "soil temperature / EC": "#1baf7a"}
for tgt, ls in [("vwc", "-"), ("logpsi", "--")]:
    b = FB.loc[(tgt, "F2b")]
    for f, c in cols_f.items():
        if f in b: ax[0].plot(b.index, b[f], ls=ls, color=c, marker="o", ms=4, label=f if tgt == "vwc" else None)
ax[0].set_xscale("log"); ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[0].set_xticks([24, 72, 120]); ax[0].set_xticklabels([24, 72, 120]); ax[0].set_ylabel("Share of mean |SHAP|")
ax[0].set_title("(a) Feature families vs horizon (F2b; solid VWC, dashed suction)", loc="left", fontsize=9.5); ax[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fr = FR.loc[("vwc", "F2b")]; fr = fr.div(fr.sum(1), axis=0)
order = sorted(fr.columns, key=lambda s: (0, int(re.findall(r"\+(\d+)h", s)[0])) if "total" in s else (1, s))
ramp = ["#cde2fb", "#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#184f95", "#0d366b"]
def colr(cname, k):
    if "max hourly" in cname: return "#eb6834"
    if "time-weighted" in cname: return "#1baf7a"
    return ramp[min(k, len(ramp) - 1)]
bottom = np.zeros(len(fr)); kk = 0
for cname in order:
    c = colr(cname, kk); kk += "total" in cname
    ax[1].bar([str(h) for h in fr.index], fr[cname], bottom=bottom, color=c, edgecolor="white", linewidth=1, label=cname); bottom += fr[cname].to_numpy()
ax[1].set_xlabel("Horizon (h)"); ax[1].set_ylabel("Share within future-rain contribution"); ax[1].set_title("(b) Which future-rain features matter (VWC, F2b)", loc="left", fontsize=9.5)
ax[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
k = ("vwc", "F2b", 72)
if k in dep:
    d = dep[k]; sc = ax[2].scatter(d.rain, d.contrib, c=d.state, s=4, cmap="viridis", alpha=0.6)
    ax[2].set_xscale("symlog", linthresh=1); ax[2].set_xlabel("GEFS forecast rain over (t, t+72h] (mm)"); ax[2].set_ylabel("SHAP contribution to ΔVWC")
    cb = fig.colorbar(sc, ax=ax[2]); cb.set_label("VWC at issue time")
    ax[2].set_title("(c) Threshold response to forecast rain (VWC, F2b, 72 h)", loc="left", fontsize=9.5)
for a in ax: a.grid(color="#eee"); [a.spines[s].set_visible(False) for s in ["top", "right"]]
fig.tight_layout(); fig.savefig(OUT / "fig9_shap.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig9_shap.pdf", bbox_inches="tight")
