"""WP7 robustness summary: ladder skill (base) vs emb240 / altcfg / loso, plus evaluation excluding fold 6 (2023Q3)."""
import sys, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
R = C.ROOT / "paper_v2/runs"; OUT = C.ROOT / "paper_v2/results"
sk = lambda g: 1 - np.sqrt(((g.y_pred - g.y_future) ** 2).sum() / (g.delta ** 2).sum())
base = pd.concat([pd.read_parquet(f) for f in (R / "ladder_v2/preds").glob("*.parquet")]); base = base[base.level.isin(["F0", "F2", "F3"]) & base.horizon.isin([24, 72, 120])]
rob = pd.concat([pd.read_parquet(f) for f in (R / "robust/preds").glob("*.parquet")])
rows = []
for (t, l, h), g in base.groupby(["target", "level", "horizon"]):
    r = dict(target=t, level=l, horizon=h, main=sk(g), excl_2023Q3=sk(g[g.fold != 6]))
    for s, gg in rob[(rob.target == t) & (rob.level == l) & (rob.horizon == h)].groupby("setting"): r[s] = sk(gg)
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT / "wp7_robustness.csv", index=False); print(T.round(3).to_string(index=False))
