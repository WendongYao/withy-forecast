import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C, metrics as M
RUN = C.ROOT / "paper_v2/runs/leaky_vs_strict"; OUT = C.ROOT / "paper_v2/results"
rows = []
for f in sorted(RUN.glob("*_h*.parquet")):
    pr, tgt, h = f.stem.split("_")[0], f.stem.split("_")[1], int(f.stem.split("_h")[1])
    P = pd.read_parquet(f); s = M.summary(P); lo, hi = M.block_bootstrap_skill(P, B=500)
    dm, pv = M.dm_test(P, h)
    rows.append(dict(protocol=pr, target=tgt, horizon=h, **s, skill_lo=lo, skill_hi=hi, dm_stat=dm, dm_p=pv))
T = pd.DataFrame(rows).sort_values(["target", "protocol", "horizon"])
T.to_csv(OUT / "wp1_leaky_vs_strict.csv", index=False)
pd.set_option("display.width", 220)
print(T[["target", "protocol", "horizon", "rmse_skill", "skill_lo", "skill_hi", "mse_skill", "r2", "r2_pers", "kge", "dm_p"]].round(3).to_string(index=False))
lab = {"S": "Strict (rolling origin, 120 h embargo, 2021-tuned)", "L1": "L1 random 5-fold split",
       "L2": "L2 no embargo (labels may enter test block)", "L3": "L3 early stopping on the test block"}
col = {"S": "#2a78d6", "L1": "#eb6834", "L2": "#1baf7a", "L3": "#eda100"}; mk = {"S": "o", "L1": "s", "L2": "^", "L3": "D"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, tgt, title in zip(axes, ["vwc", "logpsi"], ["(a) VWC", "(b) Suction (log$_{10}$ kPa)"]):
    for pr in ["S", "L1", "L2", "L3"]:
        m = T[(T.target == tgt) & (T.protocol == pr)]
        if pr == "S": ax.fill_between(m.horizon, m.skill_lo, m.skill_hi, color=col[pr], alpha=0.15, lw=0)
        ax.plot(m.horizon, m.rmse_skill, color=col[pr], marker=mk[pr], lw=2 if pr == "S" else 1.5, ms=6, label=lab[pr])
    ax.axhline(0, color="#555", lw=1); ax.set_xscale("log"); ax.set_xticks(C.HORIZONS[:1] + [6, 24, 72, 120]); ax.set_xticklabels([1, 6, 24, 72, 120])
    r2 = T[(T.target == tgt)].r2.min()
    ax.text(0.98, 0.03, f"R² ≥ {r2:.2f} for every protocol and horizon", transform=ax.transAxes, ha="right", fontsize=8, color="#555")
    ax.set_title(title, loc="left", fontsize=11); ax.set_xlabel("Forecast horizon (h)")
    ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
axes[0].set_ylabel("RMSE skill vs persistence"); axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig3_leaky_vs_strict.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig3_leaky_vs_strict.pdf", bbox_inches="tight")
