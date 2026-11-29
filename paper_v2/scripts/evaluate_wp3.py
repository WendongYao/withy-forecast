"""Evaluate WP3 variants vs base: skill + 95% weekly block-bootstrap CI, paired diff vs base, transition-class skill."""
import sys, pathlib as pl, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs/wp3/preds"; OUT = C.ROOT / "paper_v2/results"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0); B = 1000
P = pd.concat([pd.read_parquet(f) for f in R.glob("*.parquet")], ignore_index=True)
miss = [(t, l) for (t, l), g in P.groupby(["target", "level"]) if "base" not in set(g.variant)]
if miss:  # base for these levels = WP2 ladder run (identical model)
    Lb = pd.concat([pd.read_parquet(f) for f in (C.ROOT / "paper_v2/runs/ladder_v2/preds").glob("*.parquet")])
    Lb = pd.concat([Lb[(Lb.target == t) & (Lb.level == l)] for t, l in miss]).assign(variant="base", alpha=np.nan)
    P = pd.concat([P, Lb[P.columns.intersection(Lb.columns)]], ignore_index=True)
P["sm"] = (P.y_pred - P.y_future) ** 2; P["sp"] = P.delta ** 2; P["wk"] = P.ts.dt.to_period("W")
thr = np.where(P.target == "vwc", 0.005, 0.05); sgn = np.where(P.target == "vwc", 1, -1)
P["tclass"] = np.where(sgn * P.delta > thr, "wetting", np.where(sgn * P.delta < -thr, "drying", "stable"))
rows = []
for (tgt, lev, h), g in P.groupby(["target", "level", "horizon"]):
    vs = sorted(g.variant.unique()); g = g[g.groupby(["sensor", "ts"]).variant.transform("nunique") == len(vs)]
    w = g.groupby(["wk", "variant"])[["sm", "sp"]].sum().unstack("variant")
    sm = w["sm"][vs].to_numpy(); sp = w["sp"][vs[0]].to_numpy(); idx = rng.integers(0, len(w), (B, len(w)))
    pt = 1 - np.sqrt(sm.sum(0) / sp.sum()); bs = 1 - np.sqrt(sm[idx].sum(1) / sp[idx].sum(1)[:, None]); jb = vs.index("base")
    for j, v in enumerate(vs):
        gv = g[g.variant == v]; tc = gv.groupby("tclass").apply(lambda x: 1 - np.sqrt(x.sm.sum() / x.sp.sum()))
        d = bs[:, j] - bs[:, jb]
        rows.append(dict(target=tgt, level=lev, horizon=h, variant=v, skill=pt[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5),
                         diff_vs_base=pt[j] - pt[jb], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5),
                         skill_stable=tc.get("stable", np.nan), skill_wetting=tc.get("wetting", np.nan), skill_drying=tc.get("drying", np.nan),
                         alpha_mean=gv.alpha.mean(), n=len(gv)))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp3_variants.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
for tgt in ["vwc", "logpsi"]:
    print(f"\n=== {tgt}: skill (diff vs base) ===")
    t = T[T.target == tgt].copy(); t["cell"] = t.apply(lambda r: f"{r.skill:+.3f} ({r.diff_vs_base:+.3f}{'*' if (r.diff_lo > 0 or r.diff_hi < 0) and r.variant != 'base' else ' '})", axis=1)
    print(t.pivot_table(index=["level", "variant"], columns="horizon", values="cell", aggfunc="first").to_string())
    print(f"--- {tgt}: stable-class skill ---")
    print(T[T.target == tgt].pivot_table(index=["level", "variant"], columns="horizon", values="skill_stable").round(2).to_string())
