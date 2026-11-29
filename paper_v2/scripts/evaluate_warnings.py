"""WP6b probabilistic warnings + threshold sensitivity + warning lead time (from WP5 quantile forecasts).
Exceedance probability: CDF interpolated linearly between the 7 forecast quantiles (tails clipped to 0.025/0.975).
Events (at valid time t+h): suction-loss onset below T kPa given psi(t) above T (T = 10, 20, 50); VWC rise >= 0.02.
Scores: base rate, Brier score, BSS vs base rate, ROC-AUC, POD/FAR/CSI at p>=0.2 and p>=0.5, reliability (10 bins).
Lead time: onset = first hour logpsi < log10(T) after >= 24 h above; for each onset tau and horizon L, warned if the
forecast issued at tau-L for horizon L had P >= p*. Max warned lead per event and level."""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs/prob/preds"; OUT = C.ROOT / "paper_v2/results"
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]); QC = [f"q{q}" for q in QS]
P = pd.concat([pd.read_parquet(f) for f in R.glob("*.parquet")], ignore_index=True)
Q = np.sort(P[QC].to_numpy(), 1)
def cdf(thr):  # P(Y <= thr) per row
    thr = np.broadcast_to(thr, (len(Q),)); out = np.empty(len(Q))
    for i in range(len(Q)): out[i] = np.interp(thr[i], Q[i], QS, left=0.025, right=0.975)
    return out
EV = []
for T in [10, 20, 50]:
    m = (P.target == "logpsi").to_numpy(); lt = np.log10(T)
    EV.append((f"suction<{T}kPa", m & (P.y_now >= lt).to_numpy(), (P.y_future < lt).to_numpy(), lambda lt=lt: cdf(np.full(len(Q), lt))))
m = (P.target == "vwc").to_numpy()
EV.append(("VWC rise>=0.02", m, (P.delta >= 0.02).to_numpy(), lambda: 1 - cdf((P.y_now + 0.02).to_numpy())))
rows, rel, rocs, probs = [], [], {}, {}
for name, mask, obs, pf in EV:
    p_all = pf(); probs[name] = (mask, p_all)
    for (lev, h), g in P[mask].groupby(["level", "horizon"]):
        ix = g.index.to_numpy(); o = obs[ix].astype(int); p = p_all[ix]; br = o.mean()
        bs = np.mean((p - o) ** 2); bsr = np.mean((br - o) ** 2)
        r = dict(event=name, level=lev, horizon=h, n=len(ix), events=int(o.sum()), base_rate=br, brier=bs, BSS=1 - bs / bsr if bsr > 0 else np.nan,
                 AUC=roc_auc_score(o, p) if 0 < o.sum() < len(o) else np.nan)
        for pt in [0.2, 0.5]:
            w = p >= pt; hit = (w & (o == 1)).sum(); r[f"POD@{pt}"] = hit / max(o.sum(), 1); r[f"FAR@{pt}"] = (w & (o == 0)).sum() / max(w.sum(), 1)
            r[f"CSI@{pt}"] = hit / max(o.sum() + (w & (o == 0)).sum(), 1)
        rows.append(r)
        if 0 < o.sum() < len(o): rocs[(name, lev, h)] = roc_curve(o, p)[:2]
        bins = np.clip((p * 10).astype(int), 0, 9)
        for b in range(10):
            k = bins == b
            if k.sum() >= 30: rel.append(dict(event=name, level=lev, horizon=h, bin=b, p_mean=p[k].mean(), obs_freq=o[k].mean(), n=int(k.sum())))
T_ = pd.DataFrame(rows); T_.to_csv(OUT / "wp6_prob_warnings.csv", index=False); pd.DataFrame(rel).to_csv(OUT / "wp6_warning_reliability.csv", index=False)
pd.set_option("display.width", 250)
print(T_[T_.horizon.isin([24, 72])].pivot_table(index=["event", "level"], columns="horizon", values=["BSS", "AUC", "POD@0.5", "FAR@0.5"]).round(2).to_string())
# ---- lead time (suction loss) ----
D = pd.read_parquet(C.ROOT / "paper_v2/data/dataset_v5.parquet", columns=["ts", "sensor", "logpsi", "psi_eval_ok"]); D = D[D.psi_eval_ok == 1]
lead_rows = []
for T in [10, 20, 50]:
    lt = np.log10(T); mask, p_all = probs[f"suction<{T}kPa"]
    Pi = P.assign(p=p_all)[mask & (P.target == "logpsi").to_numpy()].set_index(["level", "horizon", "sensor", "ts"]).p
    for s, g in D.groupby("sensor"):
        x = g.set_index("ts").logpsi.sort_index(); below = x < lt
        prev_above = (x >= lt).astype(float).rolling(24, min_periods=24).min().shift(1) == 1
        onsets = x.index[below & prev_above & (x.index >= C.FOLDS[0])]
        for tau in onsets:
            for lev in ["F0", "F2b", "F2", "F3"]:
                rec = dict(threshold_kPa=T, sensor=s, onset=tau, level=lev)
                for pt in [0.2, 0.5]:
                    best = 0
                    for L in [1, 6, 12, 24, 48, 72, 120]:
                        v = Pi.get((lev, L, s, tau - pd.Timedelta(hours=L)), np.nan)
                        if np.isfinite(v) and v >= pt: best = L
                    rec[f"max_lead_h@{pt}"] = best
                lead_rows.append(rec)
LD = pd.DataFrame(lead_rows); LD.to_csv(OUT / "wp6_warning_leadtime.csv", index=False)
S = LD.groupby(["threshold_kPa", "level"]).agg(events=("onset", "size"), warned_any_05=("max_lead_h@0.5", lambda v: (v > 0).mean()),
     warned_ge24h_05=("max_lead_h@0.5", lambda v: (v >= 24).mean()), median_lead_05=("max_lead_h@0.5", "median"),
     warned_ge24h_02=("max_lead_h@0.2", lambda v: (v >= 24).mean()), median_lead_02=("max_lead_h@0.2", "median"))
S.to_csv(OUT / "wp6_warning_leadtime_summary.csv"); print(S.round(2).to_string())
# ---- figure 8 ----
col = {"F0": "#b7d3f6", "F2b": "#eb6834", "F2": "#2a78d6", "F3": "#104281"}
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for k, (ev, h, ttl) in enumerate([("VWC rise>=0.02", 72, "(a) VWC rise ≥ 0.02 within 72 h — ROC"), ("suction<20kPa", 24, "(b) Suction loss (< 20 kPa), 24 h — ROC")]):
    for lev in ["F0", "F2b", "F2", "F3"]:
        if (ev, lev, h) in rocs:
            f, t = rocs[(ev, lev, h)]; a = T_[(T_.event == ev) & (T_.level == lev) & (T_.horizon == h)].AUC.iloc[0]
            ax[k].plot(f, t, color=col[lev], lw=2, label=f"{lev} (AUC {a:.2f})")
    ax[k].plot([0, 1], [0, 1], color="#999", ls="--", lw=1); ax[k].set_xlabel("False alarm rate (POFD)"); ax[k].set_ylabel("Hit rate (POD)")
    ax[k].set_title(ttl, loc="left", fontsize=10); ax[k].legend(frameon=False, fontsize=8, loc="lower right")
for lev in ["F0", "F2b", "F3"]:
    s = S.reset_index(); s = s[s.level == lev]
    ax[2].plot(s.threshold_kPa, s.warned_ge24h_02, marker="o", color=col[lev], lw=2, label=f"{lev}, p ≥ 0.2")
    ax[2].plot(s.threshold_kPa, s.warned_ge24h_05, marker="s", color=col[lev], lw=1.2, ls="--", label=f"{lev}, p ≥ 0.5")
ax[2].set_xscale("log"); ax[2].set_xticks([10, 20, 50]); ax[2].set_xticklabels(["10", "20", "50"]); ax[2].set_xlabel("Suction threshold (kPa)")
ax[2].set_ylabel("Fraction of onsets warned ≥ 24 h ahead"); ax[2].set_title("(c) Warning lead time, suction-loss onsets", loc="left", fontsize=10)
ax[2].legend(frameon=False, fontsize=7.5, ncol=2)
for a in ax: a.grid(color="#eee"); [a.spines[s].set_visible(False) for s in ["top", "right"]]
fig.tight_layout(); fig.savefig(OUT / "fig8_warnings.png", dpi=200, bbox_inches="tight")
