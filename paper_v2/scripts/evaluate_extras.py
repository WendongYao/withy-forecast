"""Evaluations for the extension experiments:
 (a) relative economic value (REV, Richardson 2000) of the warning classifiers   -> results/wp6_rev.csv, wp6_rev_summary.csv, figS3_rev.png
 (b) training-history learning curve                                            -> results/wp8_learning_curve.csv, figS4_learning_curve.png
 (c) LightGBM seed sensitivity                                                   -> results/wp8_seeds.csv
 (d) long horizons (168-336 h): skill vs persistence (95% weekly block CI) and vs climatology; GEFS window-rain
     correlation with the gauge by window length                                -> results/wp8_long.csv, wp8_gefs_rain_corr.csv, figS5_long_horizon.png
 (e) compute cost from the v5 run logs                                           -> results/wp8_compute.csv
Each part is skipped if its inputs are missing."""
import sys, re, glob, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs"; OUT = C.ROOT / "paper_v2/results"; rng = np.random.default_rng(0); B = 1000
COL = {"F0": "#b7d3f6", "F1": "#6da7ec", "F2b": "#eb6834", "F2e": "#7a2e8e", "F2": "#2a78d6", "F3": "#104281"}
sk = lambda g: 1 - np.sqrt(((g.y_pred - g.y_future) ** 2).sum() / (g.delta ** 2).sum())
def style(ax):
    ax.grid(axis="y", color="#eee"); [ax.spines[s].set_visible(False) for s in ["top", "right"]]
# (a) REV
W = sorted((R / "warn/preds").glob("*.parquet"))
if W:
    P = pd.concat([pd.read_parquet(f) for f in W], ignore_index=True); A = np.round(np.arange(0.01, 1.0, 0.01), 2); rows = []; summ = []
    for (e, lev, h), g in P[P.horizon.isin([24, 72])].groupby(["ev", "level", "horizon"]):
        o = g.event.to_numpy(); p = g.p.to_numpy(); s = o.mean(); n1 = o.sum(); n0 = len(o) - n1
        if n1 == 0 or n0 == 0: continue
        thr = np.unique(np.r_[np.quantile(p, np.linspace(0, 1, 201)), A])
        HF = np.array([((p >= t) & (o == 1)).sum() / n1 for t in thr]), np.array([((p >= t) & (o == 0)).sum() / n0 for t in thr])
        def V(a, H, F):
            ec = np.minimum(a, s); ep = s * a; ef = F * a * (1 - s) + H * s * a + (1 - H) * s
            return (ec - ef) / (ec - ep)
        for a in A:
            v_all = V(a, *HF); ia = np.argmin(np.abs(thr - a))
            rows.append(dict(event=e, level=lev, horizon=h, alpha=a, V_envelope=float(np.nanmax(v_all)), V_p_eq_alpha=float(v_all[ia])))
        d = pd.DataFrame([r for r in rows if r["event"] == e and r["level"] == lev and r["horizon"] == h])
        pos = d[d.V_envelope > 0]
        summ.append(dict(event=e, level=lev, horizon=h, base_rate=s, V_max=d.V_envelope.max(), alpha_at_max=d.alpha[d.V_envelope.idxmax()],
                         alpha_lo=pos.alpha.min() if len(pos) else np.nan, alpha_hi=pos.alpha.max() if len(pos) else np.nan))
    RV = pd.DataFrame(rows); RV.to_csv(OUT / "wp6_rev.csv", index=False); S = pd.DataFrame(summ); S.to_csv(OUT / "wp6_rev_summary.csv", index=False)
    print(S.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a_, (e, h, title) in zip(ax, [("psi20", 24, "(a) Suction < 20 kPa, 24 h"), ("psi50", 24, "(b) Suction < 50 kPa, 24 h"), ("vwc02", 72, "(c) VWC rise ≥ 0.02, 72 h")]):
        for lev in ["F0", "F2b", "F3"]:
            d = RV[(RV.event == e) & (RV.horizon == h) & (RV.level == lev)]
            if len(d): a_.plot(d.alpha, d.V_envelope.clip(lower=-0.2), color=COL[lev], lw=2, label=lev)
        a_.axhline(0, color="#555", lw=0.8); a_.set_ylim(-0.2, 1); a_.set_xscale("log"); a_.set_xlabel("Cost/loss ratio C/L"); a_.set_title(title, loc="left", fontsize=10); style(a_)
    ax[0].set_ylabel("Relative economic value"); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "figS3_rev.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "figS3_rev.pdf", bbox_inches="tight")
# (b) learning curve
LC = sorted((R / "learning_curve/preds").glob("*.parquet"))
if LC:
    rows = []
    for f in LC:
        d = pd.read_parquet(f); rows.append(dict(target=d.target.iloc[0], level=d.level.iloc[0], horizon=int(d.horizon.iloc[0]), months=int(d.months.iloc[0]), skill=sk(d), ntrain_median=float(d.groupby("fold").ntrain.first().median())))
    main = pd.read_csv(OUT / "wp2_ladder_skill.csv")
    for (t, l, h), g in pd.DataFrame(rows).groupby(["target", "level", "horizon"]):
        m = main[(main.target == t) & (main.level == l) & (main.horizon == h)]
        if len(m): rows.append(dict(target=t, level=l, horizon=h, months=99, skill=float(m.skill.iloc[0]), ntrain_median=np.nan))
    T = pd.DataFrame(rows).sort_values(["target", "horizon", "level", "months"]); T.to_csv(OUT / "wp8_learning_curve.csv", index=False)
    print(T.pivot_table(index=["target", "horizon", "level"], columns="months", values="skill").round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a_, t, name in zip(ax, ["vwc", "logpsi"], ["(a) VWC, 72 h", "(b) Suction, 72 h"]):
        for l in ["F0", "F2b", "F3"]:
            d = T[(T.target == t) & (T.horizon == 72) & (T.level == l)]
            a_.plot(range(len(d)), d.skill, marker="o", color=COL[l], lw=2, label=l)
        a_.set_xticks(range(5)); a_.set_xticklabels(["3", "6", "9", "12", "all"]); a_.axhline(0, color="#555", lw=0.8)
        a_.set_xlabel("Training history (months before each test block)"); a_.set_title(name, loc="left", fontsize=10); style(a_)
    ax[0].set_ylabel("RMSE skill vs persistence"); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "figS4_learning_curve.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "figS4_learning_curve.pdf", bbox_inches="tight")
# (c) seeds
SD = sorted((R / "seeds/preds").glob("*.parquet"))
if SD:
    rows = [dict(target=d.target.iloc[0], level=d.level.iloc[0], horizon=int(d.horizon.iloc[0]), seed=int(d.seed.iloc[0]), skill=sk(d)) for d in map(pd.read_parquet, SD)]
    main = pd.read_csv(OUT / "wp2_ladder_skill.csv")
    T = pd.DataFrame(rows); g = T.groupby(["target", "level", "horizon"]).skill.agg(["min", "max", "mean"]).reset_index()
    g = g.merge(main[["target", "level", "horizon", "skill"]].rename(columns={"skill": "main"}), on=["target", "level", "horizon"]); g["range"] = g["max"] - g["min"]
    g.to_csv(OUT / "wp8_seeds.csv", index=False); print(g.round(3).to_string(index=False))
# (d) long horizons
LG = sorted((R / "ladder_long/preds").glob("*.parquet"))
if LG:
    P = pd.concat([pd.read_parquet(f) for f in LG], ignore_index=True)
    key = ["target", "horizon", "sensor", "ts"]; LV = [l for l in ["CLIM", "F0", "F1", "F2b", "F2", "F3"] if l in set(P.level)]
    P = P[P.groupby(key)["level"].transform("nunique") == len(LV)].copy(); P["sm"] = (P.y_pred - P.y_future) ** 2; P["sp"] = P.delta ** 2; P["wk"] = P.ts.dt.to_period("W")
    rows = []
    for (t, h), g in P.groupby(["target", "horizon"]):
        w = g.groupby(["wk", "level"])[["sm", "sp"]].sum().unstack("level"); sm = w["sm"][LV].to_numpy(); sp = w["sp"][LV[0]].to_numpy()
        ix = rng.integers(0, len(w), (B, len(w))); pt = 1 - np.sqrt(sm.sum(0) / sp.sum()); bs = 1 - np.sqrt(sm[ix].sum(1) / sp[ix].sum(1)[:, None])
        jc = LV.index("CLIM"); vc = 1 - np.sqrt(sm.sum(0) / sm[:, jc].sum())
        for j, l in enumerate(LV):
            rows.append(dict(target=t, horizon=h, level=l, skill=pt[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5), skill_vs_clim=vc[j], n=int((g.level == l).sum())))
    T = pd.DataFrame(rows); T.to_csv(OUT / "wp8_long.csv", index=False); print(T.round(3).to_string(index=False))
    main = pd.read_csv(OUT / "wp2_ladder_skill.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, t, name in zip(ax, ["vwc", "logpsi"], ["(a) VWC", "(b) Suction (log$_{10}$ kPa)"]):
        for l in ["F0", "F2b", "F2", "F3"]:
            d = pd.concat([main[(main.target == t) & (main.level == l)][["horizon", "skill", "lo", "hi"]], T[(T.target == t) & (T.level == l)][["horizon", "skill", "lo", "hi"]]]).sort_values("horizon")
            a_.fill_between(d.horizon, d.lo, d.hi, color=COL[l], alpha=0.15, lw=0); a_.plot(d.horizon, d.skill, marker="o", ms=4, color=COL[l], lw=2, label=l)
        a_.axvline(120, color="#bbb", lw=0.8, ls=":"); a_.axhline(0, color="#555", lw=0.8); a_.set_xscale("log")
        a_.set_xticks([1, 6, 24, 72, 120, 336]); a_.set_xticklabels([1, 6, 24, 72, 120, 336]); a_.minorticks_off(); a_.set_ylim(-0.8, 0.45)
        a_.set_xlabel("Forecast horizon (h)"); a_.set_title(name, loc="left", fontsize=11); style(a_)
    ax[0].set_ylabel("RMSE skill vs persistence"); ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "figS5_long_horizon.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "figS5_long_horizon.pdf", bbox_inches="tight")
    # GEFS window-rain skill vs gauge (issue times on the test period)
    G = pd.read_parquet(C.ROOT / "paper_v2/data/gefs_issue_matrix_long.parquet").set_index("ts")
    site = C.load().groupby("ts").first().sort_index(); r = site.rain_obs.fillna(0); cs = r.cumsum()
    idx = G.index[(G.index >= C.FOLDS[0]) & (G.index < C.FOLDS[-1]) & (G.index.hour == 6)]; rows = []
    # cumulative windows (0, k] and incremental windows (a, b] (skill beyond the first week)
    for a, k in [(0, 24), (0, 72), (0, 120), (0, 168), (0, 240), (0, 336), (72, 120), (120, 168), (168, 240), (240, 336), (168, 336)]:
        g = G.loc[idx, [f"rain_f{j}" for j in range(a + 1, k + 1)]].sum(1, min_count=k - a)
        obs = (cs.shift(-k) - cs.shift(-a)).reindex(idx); z = pd.concat([g, obs], axis=1).dropna()
        rows.append(dict(window=f"({a},{k}]", window_h=k, n=len(z), corr=float(z.corr().iloc[0, 1]),
                         spearman=float(z.corr(method="spearman").iloc[0, 1]), bias_ratio=float(z.iloc[:, 0].sum() / z.iloc[:, 1].sum())))
    T2 = pd.DataFrame(rows); T2.to_csv(OUT / "wp8_gefs_rain_corr.csv", index=False); print(T2.round(3).to_string(index=False))
# (e) compute cost
LOG = C.ROOT / "logs/v5"
if LOG.exists():
    rows = []
    pat = {"ladder": r"^(\w+) (F\w+) h=(\d+) skill=.*\((\d+)s\)", "prob": r"^\S+ (\w+) (F\w+) h=(\d+) raw90.*\((\d+)s\)", "dl": r"^\S+ (\w+) (F\w+) (\w+) seed\d \((\d+)s",
           "warn": r"^\S+ (\w+) (F\w+) h=(\d+) n=.*\((\d+)s\)"}
    for name, files in [("ladder", ["ladder.log"]), ("prob", ["prob_vwc.log", "prob_psi.log"]), ("dl", ["dl.log"]), ("warn", ["warn.log"])]:
        for fn in files:
            fp = LOG / fn
            if not fp.exists(): continue
            for line in open(fp, errors="ignore"):
                m = re.search(pat[name], line.strip())
                if m: rows.append(dict(stage=name, key=" ".join(m.groups()[:-1]), seconds=int(m.groups()[-1])))
    T = pd.DataFrame(rows)
    if len(T):
        T.to_csv(OUT / "wp8_compute_raw.csv", index=False)
        S = T.groupby("stage").seconds.agg(["count", "median", "sum"]).reset_index(); S.to_csv(OUT / "wp8_compute.csv", index=False); print(S.to_string(index=False))
