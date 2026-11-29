"""Skill stratified by test quarter, hydrological regime and season (addresses 'short test period / 2022 drought').
Uses the WP2 ladder predictions. Skill = 1 - RMSE/RMSE_persistence within each stratum; 95% CI from a weekly
moving-block bootstrap restricted to the stratum. Output: results/wp2_stratified.csv, results/figS1_stratified.png"""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/results"; R = C.ROOT / "paper_v2/runs"
rng = np.random.default_rng(0); B = 1000
LV = ["F0", "F2b", "F2", "F3"]; HS = [24, 72, 120]
fs = [f for f in (R / "ladder_v2/preds").glob("*.parquet") if f.stem.split("_")[1] in LV and int(f.stem.split("_h")[1]) in HS]
P = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
key = ["target", "horizon", "sensor", "ts"]
P = P[P.groupby(key)["level"].transform("nunique") == len(LV)].copy()
P["sm"] = (P.y_pred - P.y_future) ** 2; P["sp"] = P.delta ** 2; P["wk"] = P.ts.dt.to_period("W")
q = P.ts.dt.to_period("Q"); P["quarter"] = q.astype(str)
DR0, DR1 = pd.Timestamp("2022-05-15"), pd.Timestamp("2022-10-31")
P["period"] = np.where((P.ts >= DR0) & (P.ts <= DR1), "2022 drought", "outside drought")
P["season"] = P.ts.dt.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
thr = np.where(P.target == "vwc", 0.005, 0.05); sgn = np.where(P.target == "vwc", 1, -1)
P["transition"] = np.where(sgn * P.delta > thr, "wetting", np.where(sgn * P.delta < -thr, "drying", "stable"))
rows = []
for strat in ["quarter", "period", "season", "transition"]:
    for (tgt, h, s), g in P.groupby(["target", "horizon", strat]):
        w = g.groupby(["wk", "level"])[["sm", "sp"]].sum().unstack("level")
        sm = w["sm"][LV].to_numpy(); sp = w["sp"]["F0"].to_numpy(); nw = len(w)
        idx = rng.integers(0, nw, (B, nw))
        pt = 1 - np.sqrt(sm.sum(0) / sp.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            bs = 1 - np.sqrt(sm[idx].sum(1) / sp[idx].sum(1)[:, None])
        for j, lev in enumerate(LV):
            nl = int((g.level == lev).sum())
            rows.append(dict(stratifier=strat, stratum=s, target=tgt, horizon=h, level=lev, skill=pt[j],
                             rmse=np.sqrt(sm[:, j].sum() / nl), rmse_pers=np.sqrt(sp.sum() / nl),
                             lo=np.nanpercentile(bs[:, j], 2.5), hi=np.nanpercentile(bs[:, j], 97.5),
                             n=int((g.level == lev).sum()), weeks=nw))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp2_stratified.csv", index=False)
pv = T.pivot_table(index=["stratifier", "stratum", "target", "horizon"], columns="level", values="skill")
pv["F2b/F3"] = pv["F2b"] / pv["F3"]
pd.set_option("display.width", 200); print(pv.loc[(slice(None), slice(None), slice(None), 72)].round(3).to_string())
# figure S1: (a,b) by quarter at 72 h; (c,d) by regime at 72 h
col = {"F0": "#b7d3f6", "F2b": "#eb6834", "F2": "#2a78d6", "F3": "#104281"}
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
for r, (strat, cats) in enumerate([("quarter", sorted(P.quarter.unique())),
                                    ("regime", ["2022 drought", "outside drought", "wetting", "drying"])]):
    for c, (tgt, name) in enumerate([("vwc", "VWC"), ("logpsi", "Suction")]):
        ax = axes[r, c]
        for j, lev in enumerate(LV):
            ys, lo, hi = [], [], []
            for cat in cats:
                sel = T[(T.target == tgt) & (T.horizon == 72) & (T.level == lev) & (T.stratum == cat) &
                        (T.stratifier.isin(["quarter"] if strat == "quarter" else ["period", "transition"]))]
                v = sel.iloc[0] if len(sel) else None
                ys.append(np.nan if v is None else v.skill); lo.append(np.nan if v is None else v.lo); hi.append(np.nan if v is None else v.hi)
            x = np.arange(len(cats)) + (j - 1.5) * 0.19; ys, lo, hi = map(np.array, (ys, lo, hi))
            ax.bar(x, ys, 0.18, color=col[lev], label=lev)
            ax.errorbar(x, ys, yerr=[np.clip(ys - np.maximum(lo, -0.8), 0, None), np.clip(np.minimum(hi, 0.6) - ys, 0, None)], fmt="none", ecolor="#333", lw=0.8, capsize=1.5)
            for xi, yi in zip(x, ys):
                if yi < -0.8: ax.plot(xi, -0.77, marker="v", ms=4, color="#333")
        rp = [T[(T.target == tgt) & (T.horizon == 72) & (T.level == "F0") & (T.stratum == cat)].rmse_pers.iloc[0] for cat in cats]
        unit = "" if tgt == "vwc" else ""
        tl = [f"{cat}\n$\\sigma_p$={v:.3f}" for cat, v in zip(cats, rp)]
        ax.axhline(0, color="#555", lw=0.8); ax.set_xticks(np.arange(len(cats))); ax.set_xticklabels(tl, fontsize=7.5)
        ax.set_ylim(-0.8, 0.6); ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
        ax.set_title(f"({'abcd'[r*2+c]}) {name}, 72 h, by {'test quarter' if r == 0 else 'regime'}", loc="left", fontsize=10)
        if c == 0: ax.set_ylabel("RMSE skill vs persistence")
axes[0, 0].legend(frameon=False, fontsize=8, ncol=4, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "figS1_stratified.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "figS1_stratified.pdf", bbox_inches="tight")
print("saved")
print(T[(T.horizon == 72) & (T.stratifier == "quarter")].pivot_table(index=["target", "stratum"], columns="level", values="rmse_pers").round(4))
