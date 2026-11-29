"""Re-score earlier pipeline generations (their own saved predictions) with R^2 AND RMSE skill vs persistence.
Persistence = VWC at the issue time looked up from the raw sensor series (dataset_v3, UTC); timestamp convention of each
run verified empirically (fraction of y_true matching VWC(t+h) reported). Writes results/wp1_old_pipelines.csv + fig3b."""
import sys, glob, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
ROOT = C.ROOT; OUT = ROOT / "paper_v2/results"
V = pd.read_parquet(ROOT / "paper_v2/data/dataset_v5.parquet", columns=["ts", "sensor", "vwc"]).set_index(["sensor", "ts"]).vwc
def to_utc(s):
    s = pd.to_datetime(s.astype(str), utc=True) if s.astype(str).str.contains(r"[+-]\d\d:\d\d$").any() else pd.to_datetime(s)
    return s.dt.tz_convert("UTC").dt.tz_localize(None) if s.dt.tz is not None else s
def look(sensor, ts): return V.reindex(pd.MultiIndex.from_arrays([sensor, ts])).to_numpy()
runs = []
# G0: early level model (rolling 180d/30d splits, no gap, early stopping on the evaluation window)
x = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "reports/lgbm_noe_level/preds_lightgbm_h*_split*.csv"))
               if True], ignore_index=True) if False else None
parts = []
for f in glob.glob(str(ROOT / "reports/lgbm_noe_level/preds_lightgbm_h*_split*.csv")):
    h = int(pl.Path(f).stem.split("_h")[1].split("_")[0]); d = pd.read_csv(f); d["horizon"] = h; parts.append(d)
x = pd.concat(parts, ignore_index=True); x["ts"] = to_utc(x.ts)
runs.append(("G0 early level model (2025-10)", x.assign(y_now=look(x.sensor, x.ts), y_future=x.y_true, y_pred=x.y_pred)[["sensor", "ts", "horizon", "y_now", "y_future", "y_pred"]],
             np.mean(np.isclose(look(x.sensor, x.ts + pd.to_timedelta(x.horizon, "h")), x.y_true, atol=1e-4))))
# G1: enhanced model before the audit (no sensor column -> sensor inferred by unique match of y with VWC(t+h))
e = pd.read_parquet(ROOT / "reports/lgbm_enhanced/predictions.parquet"); e["ts"] = to_utc(e.ts)
sens = sorted(V.index.get_level_values(0).unique()); M = np.stack([look(np.repeat(s, len(e)), e.ts + pd.to_timedelta(e.h, "h")) for s in sens], 1)
hit = np.isclose(M, e.y.to_numpy()[:, None], atol=1e-6); uniq = hit.sum(1) == 1
e = e[uniq].copy(); e["sensor"] = np.array(sens)[hit[uniq].argmax(1)]
runs.append(("G1 enhanced, pre-audit (2025-10)", e.assign(horizon=e.h, y_now=look(e.sensor, e.ts), y_future=e.y, y_pred=e.yhat)[["sensor", "ts", "horizon", "y_now", "y_future", "y_pred"]], float(uniq.mean())))
# G2: hindcast with 2020 data (pre-audit)   G3: formal 'leakage-safe' run (patched labels/embargo, but early stopping on test window)
for name, f in [("G2 enhanced hindcast + 2020 data", "reports/hindcast_lgbm_enhanced_2020/main/predictions.parquet"),
                ("G3 formal run (2026-06; test-window early stopping)", "runs/formal_leakage_safe_hindcast/main/predictions.parquet")]:
    d = pd.read_parquet(ROOT / f); d["ts"] = to_utc(d.ts)
    chk = np.mean(np.isclose(look(d.sensor, d.ts + pd.to_timedelta(d.horizon, "h")), d.y_true, atol=1e-4))
    runs.append((name, d.assign(y_now=d.vwc_now, y_future=d.y_true)[["sensor", "ts", "horizon", "y_now", "y_future", "y_pred"]], chk))
# paper_v2 strict (F0, same information class as the old models: no future forcing)
n = pd.concat([pd.read_parquet(f) for f in glob.glob(str(ROOT / "paper_v2/runs/ladder_v2/preds/vwc_F0_h*.parquet"))])
runs.append(("paper_v2 strict (F0)", n[["sensor", "ts", "horizon", "y_now", "y_future", "y_pred"]], 1.0))
rows = []
for name, d, chk in runs:
    d = d.dropna()
    for h, g in d.groupby("horizon"):
        e1 = g.y_pred - g.y_future; ep = g.y_now - g.y_future; ss = ((g.y_future - g.y_future.mean()) ** 2).sum()
        rows.append(dict(pipeline=name, horizon=int(h), n=len(g), r2=1 - (e1 ** 2).sum() / ss, r2_persistence=1 - (ep ** 2).sum() / ss,
                         rmse=np.sqrt((e1 ** 2).mean()), rmse_persistence=np.sqrt((ep ** 2).mean()), skill=1 - np.sqrt((e1 ** 2).mean() / (ep ** 2).mean()),
                         period=f"{g.ts.min().date()}..{g.ts.max().date()}", label_check=round(chk, 3)))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp1_old_pipelines.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
col = {"G0": "#eb6834", "G1": "#eda100", "G2": "#e87ba4", "G3": "#1baf7a", "pa": "#2a78d6"}; mk = {"G0": "s", "G1": "^", "G2": "v", "G3": "D", "pa": "o"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for name in T.pipeline.unique():
    k = name[:2]; d = T[T.pipeline == name].sort_values("horizon")
    axes[0].plot(d.horizon, d.r2, marker=mk[k], color=col[k], lw=2 if k == "pa" else 1.5, label=name)
    axes[1].plot(d.horizon, d.skill, marker=mk[k], color=col[k], lw=2 if k == "pa" else 1.5, label=name)
p = T[T.pipeline.str.startswith("paper")].sort_values("horizon"); axes[0].plot(p.horizon, p.r2_persistence, color="#888", ls=":", lw=1.5, label="persistence (same rows as paper_v2)")
for ax, t in zip(axes, ["(a) R² (same predictions)", "(b) RMSE skill vs persistence (same predictions)"]):
    ax.set_xscale("log"); ax.set_xticks([1, 3, 6, 12, 24, 48, 120]); ax.set_xticklabels([1, 3, 6, 12, 24, 48, 120]); ax.set_xlabel("Forecast horizon (h)")
    ax.set_title(t, loc="left", fontsize=10.5); ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
axes[1].axhline(0, color="#555", lw=1); axes[0].set_ylim(0.7, 1.005); axes[1].set_yscale("symlog", linthresh=0.05); axes[1].set_ylim(-40, 0.2)
axes[1].set_yticks([-30, -10, -3, -1, -0.3, -0.1, 0, 0.05, 0.1]); axes[1].set_yticklabels(["−30", "−10", "−3", "−1", "−0.3", "−0.1", "0", "0.05", "0.1"])
h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig(OUT / "fig3b_old_pipelines.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig3b_old_pipelines.pdf", bbox_inches="tight")
