"""WP5 evaluation: coverage & width of raw quantile, CQR and ACI intervals; quantile-based CRPS (2 x mean pinball);
CRPS skill vs a persistence-centred climatological-error ensemble; reliability (empirical vs nominal quantile level);
coverage by transition class."""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs/prob/preds"; OUT = C.ROOT / "paper_v2/results"
QS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
P = pd.concat([pd.read_parquet(f) for f in R.glob("*.parquet")], ignore_index=True)
def pinball(y, q, a): d = y - q; return np.maximum(a * d, (a - 1) * d)
rows = []; rel = []
for (tgt, lev, h), g in P.groupby(["target", "level", "horizon"]):
    y = g.y_future.to_numpy()
    crps = 2 * np.mean([pinball(y, g[f"q{a}"].to_numpy(), a).mean() for a in QS])
    # reference: persistence + empirical quantiles of delta from the same test block's previous fold is not available
    # -> use unconditional quantiles of observed delta in the *training* sense approximated by pooled test deltas (conservative upper bound on skill)
    dq = {a: np.quantile(g.delta, a) for a in QS}; crps_ref = 2 * np.mean([pinball(y, g.y_now.to_numpy() + dq[a], a).mean() for a in QS])
    cov = lambda lo, hi: float(((y >= g[lo]) & (y <= g[hi])).mean()); wid = lambda lo, hi: float((g[hi] - g[lo]).mean())
    thr = 0.005 if tgt == "vwc" else 0.05; sg = 1 if tgt == "vwc" else -1
    tc = np.where(sg * g.delta > thr, "wetting", np.where(sg * g.delta < -thr, "drying", "stable"))
    r = dict(target=tgt, level=lev, horizon=h, n=len(g), crps=crps, crps_skill_vs_uncond=1 - crps / crps_ref,
             raw90_cov=cov("q0.05", "q0.95"), raw90_width=wid("q0.05", "q0.95"), cqr90_cov=cov("cqr90_lo", "cqr90_hi"), cqr90_width=wid("cqr90_lo", "cqr90_hi"),
             cqr80_cov=cov("cqr80_lo", "cqr80_hi"), aci90_cov=cov("aci90_lo", "aci90_hi"), aci90_width=wid("aci90_lo", "aci90_hi"))
    for c in ["stable", "wetting", "drying"]:
        m = tc == c; r[f"aci90_cov_{c}"] = float(((y[m] >= g.aci90_lo[m]) & (y[m] <= g.aci90_hi[m])).mean()) if m.any() else np.nan
    rows.append(r)
    for a in QS: rel.append(dict(target=tgt, level=lev, horizon=h, nominal=a, empirical=float((y <= g[f"q{a}"]).mean())))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp5_probabilistic.csv", index=False); Rl = pd.DataFrame(rel); Rl.to_csv(OUT / "wp5_reliability.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, tgt in zip(axes, ["vwc", "logpsi"]):
    for lev, c in zip(["F0", "F2b", "F2", "F3"], ["#b7d3f6", "#eb6834", "#2a78d6", "#104281"]):
        d = Rl[(Rl.target == tgt) & (Rl.level == lev) & (Rl.horizon == 72)]
        if len(d): ax.plot(d.nominal, d.empirical, marker="o", color=c, label=lev)
    ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=1); ax.set_title(f"({'a' if tgt=='vwc' else 'b'}) {'VWC' if tgt=='vwc' else 'Suction'}, 72 h (raw quantiles)", loc="left", fontsize=10)
    ax.set_xlabel("Nominal quantile level"); ax.grid(color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
axes[0].set_ylabel("Empirical non-exceedance"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig7_reliability.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig7_reliability.pdf", bbox_inches="tight")
