"""WP2e: does GEFS ensemble information (spread, exceedance probabilities; level F2e) add to the ensemble mean (F2b)?
Paired comparison on identical rows. Deterministic (ladder), probabilistic (run_prob) and warning (run_warn_clf) outputs.
95% CIs from a weekly moving-block bootstrap of paired differences.
Writes results/wp2e_det.csv, wp2e_prob.csv, wp2e_warn.csv, figS2_ensemble.png"""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs"; OUT = C.ROOT / "paper_v2/results"; rng = np.random.default_rng(0); B = 1000
QS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
def boot_idx(n): return rng.integers(0, n, (B, n))
# ---- deterministic
L = pd.concat([pd.read_parquet(f) for f in (R / "ladder_v2/preds").glob("*_F2b_h*.parquet")] +
              [pd.read_parquet(f) for f in (R / "ladder_v2/preds").glob("*_F3_h*.parquet")] +
              [pd.read_parquet(f) for f in (R / "ladder_ens/preds").glob("*_F2e_h*.parquet")], ignore_index=True)
key = ["target", "horizon", "sensor", "ts"]; L = L[L.groupby(key)["level"].transform("nunique") == 3].copy()
L["sm"] = (L.y_pred - L.y_future) ** 2; L["sp"] = L.delta ** 2; L["wk"] = L.ts.dt.to_period("W")
rows = []
for (t, h), g in L.groupby(["target", "horizon"]):
    w = g.groupby(["wk", "level"])[["sm", "sp"]].sum().unstack("level"); sm = w["sm"][["F2b", "F2e", "F3"]].to_numpy(); sp = w["sp"]["F2b"].to_numpy()
    pt = 1 - np.sqrt(sm.sum(0) / sp.sum()); ix = boot_idx(len(w)); bs = 1 - np.sqrt(sm[ix].sum(1) / sp[ix].sum(1)[:, None]); d = bs[:, 1] - bs[:, 0]
    rows.append(dict(target=t, horizon=h, F2b=pt[0], F2e=pt[1], F3=pt[2], diff=pt[1] - pt[0], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5)))
DET = pd.DataFrame(rows); DET.to_csv(OUT / "wp2e_det.csv", index=False); print(DET.round(3).to_string(index=False))
# ---- probabilistic
def pinball(y, q, a): d = y - q; return np.maximum(a * d, (a - 1) * d)
P = pd.concat([pd.read_parquet(f) for f in (R / "prob/preds").glob("*_F2[be]_h*.parquet")], ignore_index=True)
P = P[P.groupby(key)["level"].transform("nunique") == 2].copy(); P["wk"] = P.ts.dt.to_period("W")
P["crps"] = 2 * np.mean([pinball(P.y_future, P[f"q{a}"], a) for a in QS], axis=0)
rows = []
for (t, h), g in P.groupby(["target", "horizon"]):
    dq = {a: np.quantile(g[g.level == "F2b"].delta, a) for a in QS}
    ref = 2 * np.mean([pinball(g.y_future, g.y_now + dq[a], a) for a in QS], axis=0); g = g.assign(ref=ref)
    w = g.groupby(["wk", "level"])[["crps", "ref"]].sum().unstack("level"); c = w["crps"][["F2b", "F2e"]].to_numpy(); rf = w["ref"]["F2b"].to_numpy()
    ix = boot_idx(len(w)); bs = 1 - c[ix].sum(1) / rf[ix].sum(1)[:, None]; d = bs[:, 1] - bs[:, 0]
    r = dict(target=t, horizon=h, crpss_F2b=1 - c[:, 0].sum() / rf.sum(), crpss_F2e=1 - c[:, 1].sum() / rf.sum(), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5))
    thr = 0.005 if t == "vwc" else 0.05; sg = 1 if t == "vwc" else -1
    for lev in ["F2b", "F2e"]:
        gl = g[g.level == lev]; y = gl.y_future
        r[f"raw90_cov_{lev}"] = ((y >= gl["q0.05"]) & (y <= gl["q0.95"])).mean(); r[f"raw90_w_{lev}"] = (gl["q0.95"] - gl["q0.05"]).mean()
        r[f"aci90_cov_{lev}"] = ((y >= gl.aci90_lo) & (y <= gl.aci90_hi)).mean(); r[f"aci90_w_{lev}"] = (gl.aci90_hi - gl.aci90_lo).mean()
        m = sg * gl.delta > thr; r[f"aci90_cov_wet_{lev}"] = ((y[m] >= gl.aci90_lo[m]) & (y[m] <= gl.aci90_hi[m])).mean()
    rows.append(r)
PR = pd.DataFrame(rows); PR.to_csv(OUT / "wp2e_prob.csv", index=False); print(PR.round(3).to_string(index=False))
# ---- warnings
W = pd.concat([pd.read_parquet(f) for f in (R / "warn/preds").glob("*_F2[be]_h*.parquet")], ignore_index=True)
W = W[W.groupby(["ev", "horizon", "sensor", "ts"])["level"].transform("nunique") == 2].copy(); W["wk"] = W.ts.dt.to_period("W")
rows = []
for (e, h), g in W.groupby(["ev", "horizon"]):
    r = dict(event=e, horizon=h, events=int(g[g.level == "F2b"].event.sum()))
    g = g.assign(bs=(g.p - g.event) ** 2, bsr=(g[g.level == "F2b"].event.mean() - g.event) ** 2)
    w = g.groupby(["wk", "level"])[["bs", "bsr"]].sum().unstack("level"); b = w["bs"][["F2b", "F2e"]].to_numpy(); br = w["bsr"]["F2b"].to_numpy()
    ix = boot_idx(len(w)); bb = 1 - b[ix].sum(1) / br[ix].sum(1)[:, None]; d = bb[:, 1] - bb[:, 0]
    for j, lev in enumerate(["F2b", "F2e"]):
        gl = g[g.level == lev]; o = gl.event.to_numpy(); p = gl.p.to_numpy()
        r[f"BSS_{lev}"] = 1 - b[:, j].sum() / br.sum(); r[f"AUC_{lev}"] = roc_auc_score(o, p) if 0 < o.sum() < len(o) else np.nan
        wv = p >= 0.2; r[f"POD_{lev}"] = (wv & (o == 1)).sum() / max(o.sum(), 1); r[f"FAR_{lev}"] = (wv & (o == 0)).sum() / max(wv.sum(), 1)
    r["dBSS_lo"], r["dBSS_hi"] = np.percentile(d, 2.5), np.percentile(d, 97.5); rows.append(r)
WR = pd.DataFrame(rows); WR.to_csv(OUT / "wp2e_warn.csv", index=False); print(WR[WR.horizon.isin([24, 72])].round(3).to_string(index=False))
# ---- figure S2
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); c2b, c2e = "#eb6834", "#7a2e8e"
for t, ls in [("vwc", "-"), ("logpsi", "--")]:
    d = DET[DET.target == t].sort_values("horizon"); nm = "VWC" if t == "vwc" else "suction"
    ax[0].plot(d.horizon, d.F2b, ls=ls, color=c2b, marker="o", ms=4, label=f"F2b {nm}"); ax[0].plot(d.horizon, d.F2e, ls=ls, color=c2e, marker="s", ms=4, label=f"F2e {nm}")
    p = PR[PR.target == t].sort_values("horizon")
    ax[1].plot(p.horizon, p.crpss_F2b, ls=ls, color=c2b, marker="o", ms=4, label=f"F2b {nm}"); ax[1].plot(p.horizon, p.crpss_F2e, ls=ls, color=c2e, marker="s", ms=4, label=f"F2e {nm}")
for a in ax[:2]: a.set_xscale("log"); a.set_xticks(C.HORIZONS); a.set_xticklabels(C.HORIZONS); a.axhline(0, color="#555", lw=0.8); a.set_xlabel("Forecast horizon (h)")
ax[0].set_ylabel("RMSE skill vs persistence"); ax[0].set_title("(a) Deterministic skill", loc="left", fontsize=10)
ax[1].set_ylabel("CRPS skill"); ax[1].set_title("(b) Probabilistic skill", loc="left", fontsize=10); ax[0].legend(frameon=False, fontsize=7.5)
ev = ["vwc02", "psi50", "psi20", "psi10"]; x = np.arange(len(ev))
for k, (h, cc) in enumerate([(24, "#c9a0dc"), (72, "#7a2e8e")]):
    s = WR[WR.horizon == h].set_index("event").reindex(ev); dv = s.BSS_F2e - s.BSS_F2b
    ax[2].bar(x + (k - 0.5) * 0.36, dv, 0.34, color=cc, label=f"{h} h")
    ax[2].errorbar(x + (k - 0.5) * 0.36, dv, yerr=[np.clip(dv - s.dBSS_lo, 0, None), np.clip(s.dBSS_hi - dv, 0, None)], fmt="none", ecolor="#333", lw=0.8, capsize=2)
ax[2].set_xticks(x); ax[2].set_xticklabels(["VWC rise\n≥0.02", "ψ<50 kPa", "ψ<20 kPa", "ψ<10 kPa"], fontsize=8); ax[2].axhline(0, color="#555", lw=0.8)
ax[2].set_ylabel("ΔBSS (F2e − F2b)"); ax[2].set_title("(c) Warnings: gain from ensemble features", loc="left", fontsize=10); ax[2].legend(frameon=False, fontsize=8)
for a in ax: a.grid(axis="y", color="#eee"); [a.spines[k].set_visible(False) for k in ["top", "right"]]
fig.tight_layout(); fig.savefig(OUT / "figS2_ensemble.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "figS2_ensemble.pdf", bbox_inches="tight"); print("saved")
