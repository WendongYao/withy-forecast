"""Evaluate the dedicated warning classifiers (runs/warn): BSS vs base rate, ROC-AUC, POD/FAR/CSI at p>=0.2/0.5,
reliability; warning lead time for suction-loss onsets (dry precondition 24 h and 6 h). Writes results/wp6_warn_*.csv, fig8."""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs/warn/preds"; OUT = C.ROOT / "paper_v2/results"
P = pd.concat([pd.read_parquet(f) for f in R.glob("*.parquet")], ignore_index=True)
NAME = {"psi10": "suction < 10 kPa", "psi20": "suction < 20 kPa", "psi50": "suction < 50 kPa", "vwc02": "VWC rise ≥ 0.02"}
rows, rel, rocs = [], [], {}
for (e, lev, h), g in P.groupby(["ev", "level", "horizon"]):
    o = g.event.to_numpy(); p = g.p.to_numpy(); br = o.mean(); bs = np.mean((p - o) ** 2); bsr = np.mean((br - o) ** 2)
    r = dict(event=e, level=lev, horizon=h, n=len(g), events=int(o.sum()), base_rate=br, brier=bs, BSS=1 - bs / bsr, AUC=roc_auc_score(o, p) if 0 < o.sum() < len(o) else np.nan)
    for pt in [0.2, 0.5]:
        w = p >= pt; hit = (w & (o == 1)).sum(); fa = (w & (o == 0)).sum()
        r[f"POD@{pt}"] = hit / max(o.sum(), 1); r[f"FAR@{pt}"] = fa / max(w.sum(), 1); r[f"CSI@{pt}"] = hit / max(o.sum() + fa, 1)
    rows.append(r)
    if 0 < o.sum() < len(o): rocs[(e, lev, h)] = roc_curve(o, p)[:2]
    edges = np.linspace(0, 1, 11); b = np.clip(np.digitize(p, edges) - 1, 0, 9)
    for k in range(10):
        m = b == k
        if m.sum() >= 20: rel.append(dict(event=e, level=lev, horizon=h, p_mean=p[m].mean(), obs_freq=o[m].mean(), n=int(m.sum())))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp6_warn_scores.csv", index=False); RL = pd.DataFrame(rel); RL.to_csv(OUT / "wp6_warn_reliability.csv", index=False)
pd.set_option("display.width", 250)
print(T[T.horizon.isin([24, 72])].pivot_table(index=["event", "level"], columns="horizon", values=["AUC", "BSS", "POD@0.2", "FAR@0.2", "POD@0.5", "FAR@0.5"]).round(2).to_string())
# lead time
D = pd.read_parquet(C.ROOT / "paper_v2/data/dataset_v5.parquet", columns=["ts", "sensor", "logpsi", "psi_eval_ok"]); D = D[D.psi_eval_ok == 1]
lead = []
for e, T_kpa in [("psi10", 10), ("psi20", 20), ("psi50", 50)]:
    lt = np.log10(T_kpa); Pi = P[P.ev == e].set_index(["level", "horizon", "sensor", "ts"]).p
    for pre in [24, 6]:
        for s, g in D.groupby("sensor"):
            x = g.set_index("ts").logpsi.sort_index()
            prev = (x >= lt).astype(float).rolling(pre, min_periods=pre).min().shift(1) == 1
            for tau in x.index[(x < lt) & prev & (x.index >= C.FOLDS[0])]:
                for lev in ["F0", "F2b", "F2", "F3"]:
                    rec = dict(threshold_kPa=T_kpa, dry_precondition_h=pre, sensor=s, onset=tau, level=lev)
                    for pt in [0.2, 0.5]:
                        best = 0
                        for L in [1, 6, 12, 24, 48, 72, 120]:
                            v = Pi.get((lev, L, s, tau - pd.Timedelta(hours=L)), np.nan)
                            if np.isfinite(v) and v >= pt: best = L
                        rec[f"max_lead_h@{pt}"] = best
                    lead.append(rec)
LD = pd.DataFrame(lead); LD.to_csv(OUT / "wp6_warn_leadtime.csv", index=False)
S = LD.groupby(["threshold_kPa", "dry_precondition_h", "level"]).agg(onsets=("onset", "size"),
    warned_ge24h_p02=("max_lead_h@0.2", lambda v: (v >= 24).mean()), warned_ge6h_p02=("max_lead_h@0.2", lambda v: (v >= 6).mean()),
    median_lead_p02=("max_lead_h@0.2", "median"), warned_ge24h_p05=("max_lead_h@0.5", lambda v: (v >= 24).mean()), median_lead_p05=("max_lead_h@0.5", "median"))
S.to_csv(OUT / "wp6_warn_leadtime_summary.csv"); print(S.round(2).to_string())
# figure 8
col = {"F0": "#b7d3f6", "F2b": "#eb6834", "F2": "#2a78d6", "F3": "#104281"}
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
for k, (e, h, ttl) in enumerate([("vwc02", 72, "(a) VWC rise ≥ 0.02 within 72 h"), ("psi20", 24, "(b) Suction loss < 20 kPa, 24 h")]):
    for lev in ["F0", "F2b", "F2", "F3"]:
        if (e, lev, h) in rocs:
            f, t = rocs[(e, lev, h)]; a = T[(T.event == e) & (T.level == lev) & (T.horizon == h)].AUC.iloc[0]
            ax[k].plot(f, t, color=col[lev], lw=2, label=f"{lev} (AUC {a:.2f})")
    ax[k].plot([0, 1], [0, 1], color="#999", ls="--", lw=1); ax[k].set_xlabel("False alarm rate (POFD)"); ax[k].set_ylabel("Hit rate (POD)")
    ax[k].set_title(ttl, loc="left", fontsize=10); ax[k].legend(frameon=False, fontsize=8, loc="lower right")
for lev in ["F0", "F2b", "F3"]:
    d = RL[(RL.event == "psi20") & (RL.level == lev) & (RL.horizon == 24)]
    ax[2].plot(d.p_mean, d.obs_freq, marker="o", color=col[lev], lw=1.8, label=lev)
ax[2].plot([0, 1], [0, 1], color="#999", ls="--", lw=1); ax[2].set_xlabel("Forecast probability"); ax[2].set_ylabel("Observed frequency")
ax[2].set_title("(c) Reliability, suction < 20 kPa, 24 h", loc="left", fontsize=10); ax[2].legend(frameon=False, fontsize=8)
s = S.reset_index(); s = s[s.dry_precondition_h == 6]
for lev in ["F0", "F2b", "F3"]:
    d = s[s.level == lev]; ax[3].plot(d.threshold_kPa, d.warned_ge6h_p02, marker="o", color=col[lev], lw=2, label=f"{lev}: ≥ 6 h ahead")
    ax[3].plot(d.threshold_kPa, d.warned_ge24h_p02, marker="s", color=col[lev], lw=1.2, ls="--", label=f"{lev}: ≥ 24 h ahead")
n_on = s.groupby("threshold_kPa").onsets.first().to_dict()
ax[3].set_xscale("log"); ax[3].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[3].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax[3].set_xticks([10, 20, 50]); ax[3].set_xticklabels([f"{k}\n(n={n_on.get(k, 0)})" for k in [10, 20, 50]])
ax[3].set_xlabel("Suction threshold (kPa), onsets"); ax[3].set_ylabel("Fraction of onsets warned (p ≥ 0.2)")
ax[3].set_title("(d) Warning lead time (6 h dry precondition)", loc="left", fontsize=10); ax[3].legend(frameon=False, fontsize=7.5, ncol=2); ax[3].set_ylim(-0.02, 1.02)
for a in ax: a.grid(color="#eee"); [a.spines[sp].set_visible(False) for sp in ["top", "right"]]
fig.tight_layout(); fig.savefig(OUT / "fig8_warnings.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig8_warnings.pdf", bbox_inches="tight")
