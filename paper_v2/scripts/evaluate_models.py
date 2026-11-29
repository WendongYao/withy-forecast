"""WP4 model matrix: all models scored on the common rows of each (target, level, horizon); weekly block-bootstrap CI;
paired difference vs LightGBM (base). DL models = mean of seeds (ensemble). Writes results/wp4_model_matrix.csv + fig6."""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs"; OUT = C.ROOT / "paper_v2/results"; rng = np.random.default_rng(0); B = 1000
keep = ["ts", "sensor", "y_now", "y_future", "delta", "y_pred", "target", "level", "horizon"]
parts = []
for f in (R / "ladder_v2/preds").glob("*.parquet"):
    d = pd.read_parquet(f); d["model"] = "LightGBM"; parts.append(d[keep + ["model"]])
best = sys.argv[1] if len(sys.argv) > 1 else None   # e.g. "hurdle" -> also add LightGBM-<variant>
if best:
    for f in (R / "wp3/preds").glob(f"*_{best}_h*.parquet"):
        d = pd.read_parquet(f); d["model"] = f"LightGBM+{best}"; parts.append(d[keep + ["model"]])
for f in (R / "baselines/preds").glob("*.parquet"):
    d = pd.read_parquet(f); d = d.dropna(subset=["y_pred"]); parts.append(d[keep + ["model"]])
dl = [pd.read_parquet(f) for f in (R / "dl/preds").glob("*.parquet")]
if dl:
    d = pd.concat(dl); d = d.groupby(["target", "level", "model", "horizon", "sensor", "ts"], as_index=False).agg(
        y_now=("y_now", "first"), y_future=("y_future", "first"), delta=("delta", "first"), y_pred=("y_pred", "mean"))
    d["model"] = d.model.map({"lstm": "LSTM (default hp)", "lstmT": "LSTM (seq2seq, tuned)", "tide": "TiDE-MLP (default hp)", "tideT": "TiDE-MLP (tuned)"}); parts.append(d[keep + ["model"]])
P = pd.concat(parts, ignore_index=True)
# forcing-free models (damped, clim) are valid at every level: replicate them
ff = P[P.model.isin(["damped", "clim"])]
P = pd.concat([P[~P.model.isin(["damped", "clim"])]] + [ff.assign(level=l) for l in sorted(P.level.unique())], ignore_index=True)
P["model"] = P.model.replace({"damped": "Damped persistence", "clim": "Climatology", "ridge": "Ridge ARX", "bucket": "Bucket (conceptual)"})
P["sm"] = (P.y_pred - P.y_future) ** 2; P["sp"] = P.delta ** 2; P["wk"] = P.ts.dt.to_period("W")
rows = []
for (tgt, lev, h), g in P.groupby(["target", "level", "horizon"]):
    ms = sorted(g.model.unique()); g = g[g.groupby(["sensor", "ts"]).model.transform("nunique") == len(ms)]
    if g.empty: continue
    w = g.groupby(["wk", "model"])[["sm", "sp"]].sum().unstack("model"); sm = w["sm"][ms].to_numpy(); sp = w["sp"][ms[0]].to_numpy()
    idx = rng.integers(0, len(w), (B, len(w))); pt = 1 - np.sqrt(sm.sum(0) / sp.sum()); bs = 1 - np.sqrt(sm[idx].sum(1) / sp[idx].sum(1)[:, None])
    jb = ms.index("LightGBM") if "LightGBM" in ms else 0
    for j, m in enumerate(ms):
        d = bs[:, j] - bs[:, jb]
        rows.append(dict(target=tgt, level=lev, horizon=h, model=m, skill=pt[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5),
                         diff_vs_lgbm=pt[j] - pt[jb], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5), n=int(len(g) / len(ms))))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp4_model_matrix.csv", index=False)
pd.set_option("display.width", 250)
print(T.pivot_table(index=["target", "level", "model"], columns="horizon", values="skill").round(3).to_string())
levels = [l for l in ["F0", "F2b", "F2", "F3"] if l in T.level.unique()]
COL = {"LightGBM": "#2a78d6", f"LightGBM+{best}": "#104281", "LSTM (seq2seq, tuned)": "#eb6834", "TiDE-MLP (tuned)": "#1baf7a", "Ridge ARX": "#eda100",
       "Bucket (conceptual)": "#e87ba4", "Damped persistence": "#888888", "Climatology": "#bbbbbb"}
fig, axes = plt.subplots(2, len(levels), figsize=(3.6 * len(levels), 7), sharex=True)
for r, tgt in enumerate(["vwc", "logpsi"]):
    for c, lev in enumerate(levels):
        ax = axes[r, c]
        for m in [k for k in COL if k in T.model.unique()]:
            d = T[(T.target == tgt) & (T.level == lev) & (T.model == m)].sort_values("horizon")
            if m == "Climatology" or d.empty: continue
            ax.plot(d.horizon, d.skill, marker="o", ms=3.5, lw=1.8 if "LightGBM" in m else 1.3, color=COL[m], label=m)
        ax.axhline(0, color="#555", lw=0.8); ax.set_xscale("log"); ax.set_xticks([1, 6, 24, 72, 120]); ax.set_xticklabels([1, 6, 24, 72, 120])
        ax.set_ylim(-0.4, 0.35); ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
        ax.set_title(f"({'abcdefgh'[r * len(levels) + c]}) {'VWC' if tgt == 'vwc' else 'Suction'} · {lev}", loc="left", fontsize=10)
        if c == 0: ax.set_ylabel("RMSE skill vs persistence")
        if r == 1: ax.set_xlabel("Horizon (h)")
h_, l_ = axes[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, ncol=4, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(); fig.savefig(OUT / "fig6_model_matrix.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig6_model_matrix.pdf", bbox_inches="tight")
