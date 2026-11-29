import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C, metrics as M
OUT = C.ROOT / "paper_v2/results"; R = C.ROOT / "paper_v2/runs"
rng = np.random.default_rng(0); B = 1000
P = pd.concat([pd.read_parquet(f) for f in (R / "ladder_v2/preds").glob("*.parquet")], ignore_index=True)
key = ["target", "horizon", "sensor", "ts"]
LV = [l for l in ["F0", "F1", "F2b", "F2", "F3"] if l in set(P.level)]
P = P[P.groupby(key)["level"].transform("nunique") == len(LV)]
P["sm"] = (P.y_pred - P.y_future) ** 2; P["sp"] = P.delta ** 2; P["wk"] = P.ts.dt.to_period("W")
rows = []
for (tgt, h), g in P.groupby(["target", "horizon"]):
    w = g.groupby(["wk", "level"])[["sm", "sp"]].sum().unstack("level")
    sm = w["sm"][LV].to_numpy(); sp = w["sp"]["F0"].to_numpy()
    idx = rng.integers(0, len(w), (B, len(w)))
    pt = 1 - np.sqrt(sm.sum(0) / sp.sum()); bs = 1 - np.sqrt(sm[idx].sum(1) / sp[idx].sum(1)[:, None])
    for j, lev in enumerate(LV):
        gl = g[g.level == lev]; s = M.summary(gl); dm, pv = M.dm_test(gl, h)
        r = dict(target=tgt, horizon=h, level=lev, skill=pt[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5),
                 mse_skill=s["mse_skill"], kge=s["kge"], bias=s["bias"], rmse=s["rmse"], rmse_pers=s["rmse_pers"], dm_p_vs_pers=pv, n=s["n"])
        if j > 0:
            d = bs[:, j] - bs[:, 0]; r.update(diff_vs_F0=pt[j] - pt[0], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5))
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT / "wp2_ladder_skill.csv", index=False)
pd.set_option("display.width", 220)
print(T[["target", "horizon", "level", "skill", "lo", "hi", "mse_skill", "diff_vs_F0", "diff_lo", "diff_hi", "dm_p_vs_pers"]].round(3).to_string(index=False))
sk = lambda g: 1 - np.sqrt(g.sm.sum() / g.sp.sum())
P.groupby(["target", "level", "horizon", "sensor"]).apply(sk).unstack("sensor").round(3).to_csv(OUT / "wp2_skill_by_sensor.csv")
P.groupby(["target", "level", "horizon", "fold"]).apply(sk).unstack("fold").round(3).to_csv(OUT / "wp2_skill_by_fold.csv")
thr = np.where(P.target == "vwc", 0.005, 0.05); sgn = np.where(P.target == "vwc", 1, -1)
P["tclass"] = np.where(sgn * P.delta > thr, "wetting", np.where(sgn * P.delta < -thr, "drying", "stable"))
TC = P.groupby(["target", "level", "horizon", "tclass"]).apply(sk).unstack("tclass").round(3); TC.to_csv(OUT / "wp2_skill_by_transition.csv")
# degradation
Dg = pd.concat([pd.read_parquet(f) for f in (R / "degrade_v2/preds").glob("*.parquet")], ignore_index=True)
ref = T.set_index(["target", "horizon", "level"]).skill
drow = []
for (tgt, h, lev), g in Dg.groupby(["target", "horizon", "level"]):
    _, kind, val = lev.split(":"); e = g.y_pred - g.y_future
    drow.append(dict(target=tgt, horizon=h, kind=kind, val=float(val), skill=1 - np.sqrt((e ** 2).mean() / (g.delta ** 2).mean())))
DG = pd.DataFrame(drow); DG.to_csv(OUT / "wp2_degradation.csv", index=False)
# fig 4: ladder
col = {"F0": "#b7d3f6", "F1": "#6da7ec", "F2b": "#eb6834", "F2": "#2a78d6", "F3": "#104281"}; mk = {"F0": "o", "F1": "v", "F2b": "P", "F2": "s", "F3": "D"}
lab = {"F0": "F0 site sensors + past rain", "F1": "F1 + future evaporative demand (ERA5 T, VPD, SW↓)",
       "F2b": "F2b + GEFS forecast (operational)", "F2": "F2 + ERA5-Land future rain", "F3": "F3 + observed future rain (upper bound)"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
for ax, tgt, title in zip(axes, ["vwc", "logpsi"], ["(a) VWC", "(b) Suction (log$_{10}$ kPa)"]):
    for lev in LV:
        m = T[(T.target == tgt) & (T.level == lev)].sort_values("horizon")
        ax.fill_between(m.horizon, m.lo, m.hi, color=col[lev], alpha=0.18, lw=0)
        ax.plot(m.horizon, m.skill, color=col[lev], marker=mk[lev], lw=2, ms=5.5, label=lab[lev])
    ax.axhline(0, color="#555", lw=1); ax.set_xscale("log"); ax.set_xticks(C.HORIZONS); ax.set_xticklabels(C.HORIZONS)
    ax.set_title(title, loc="left", fontsize=11); ax.set_xlabel("Forecast horizon (h)")
    ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
axes[0].set_ylabel("RMSE skill vs persistence"); axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig4_forcing_ladder_v2.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig4_forcing_ladder_v2.pdf", bbox_inches="tight")
# fig 5: degradation (h=72), skill relative to perfect F3 and F0 reference lines
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
kinds = [("shift", "Timing error ±h", [0, 3, 6, 12]), ("noise", "Magnitude noise σ (log)", [0, 0.3, 0.6]),
         ("miss", "Missed rain-days (fraction)", [0, 0.2, 0.4]), ("bias", "Systematic bias ×", [0.7, 1.0, 1.3])]
kc = {"shift": "#2a78d6", "noise": "#eb6834", "miss": "#1baf7a", "bias": "#eda100"}
for ax, tgt, title in zip(axes, ["vwc", "logpsi"], ["(a) VWC, 72 h", "(b) Suction, 72 h"]):
    f3 = ref[(tgt, 72, "F3")]; f2 = ref[(tgt, 72, "F2")]; f0 = ref[(tgt, 72, "F0")]
    pos = 0; ticks = []; tl = []
    for kind, name, vals in kinds:
        xs = []; ys = []
        for v in vals:
            base_v = 1.0 if kind == "bias" else 0
            y = f3 if v == base_v else DG[(DG.target == tgt) & (DG.horizon == 72) & (DG.kind == kind) & (np.isclose(DG.val, v))].skill.values[0]
            xs.append(pos); ys.append(y); ticks.append(pos); tl.append(f"{v:g}"); pos += 1
        ax.plot(xs, ys, color=kc[kind], marker="o", lw=2, label=name); pos += 0.7
    ax.axhline(f2, color="#2a78d6", ls="--", lw=1); ax.text(pos - 0.6, f2, " F2 (ERA5)", va="bottom", ha="right", fontsize=7.5, color="#2a78d6")
    if (tgt, 72, "F2b") in ref.index:
        f2b = ref[(tgt, 72, "F2b")]; ax.axhline(f2b, color="#eb6834", ls="--", lw=1); ax.text(pos - 0.6, f2b, " F2b (GEFS)", va="bottom", ha="right", fontsize=7.5, color="#eb6834")
    ax.axhline(f0, color="#888", ls=":", lw=1); ax.text(pos - 0.6, f0, " F0", va="bottom", ha="right", fontsize=7.5, color="#666")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=8); ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
axes[0].set_ylabel("RMSE skill vs persistence"); h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=8.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(); fig.savefig(OUT / "fig5_rain_degradation_72h.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig5_rain_degradation_72h.pdf", bbox_inches="tight")
print(DG.pivot_table(index=["kind", "val"], columns=["target", "horizon"], values="skill").round(3))
print(TC.loc[(slice(None), slice(None), [24, 72, 120]), :].to_string())
