"""WP6 event-oriented verification (slope-monitoring relevant).
E_psi: suction-loss onset within horizon: logpsi(t+h) < log10(20 kPa) while logpsi(t) >= log10(20)  (wetting into near-saturation)
E_vwc: strong wetting: VWC(t+h) - VWC(t) >= 0.02
Deterministic: event forecast if the predicted value crosses the same threshold -> POD, FAR, CSI, frequency bias.
Score-based: ROC-AUC using the predicted change as the score (persistence has no skill by construction: AUC 0.5).
Inputs: ladder_v2 point forecasts (LightGBM, F0-F3[, F2b]); optional run dirs given as args."""
import sys, pathlib as pl, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/results"; TH = np.log10(20.0)
dirs = [C.ROOT / "paper_v2/runs/ladder_v2/preds"] + [pl.Path(a) for a in sys.argv[1:]]
P = pd.concat([pd.read_parquet(f) for d in dirs for f in d.glob("*.parquet")], ignore_index=True)
if "variant" not in P: P["variant"] = "base"
rows = []
for (tgt, lev, h), g in P.groupby(["target", "level", "horizon"]):
    if tgt == "logpsi":
        g = g[g.y_now >= TH]; obs = g.y_future < TH; fc = g.y_pred < TH; score = -g.delta_pred
    else:
        obs = g.delta >= 0.02; fc = g.delta_pred >= 0.02; score = g.delta_pred
    hits = int((obs & fc).sum()); miss = int((obs & ~fc).sum()); fa = int((~obs & fc).sum())
    rows.append(dict(target=tgt, level=lev, horizon=h, n=len(g), base_rate=obs.mean(), events=int(obs.sum()),
                     POD=hits / max(hits + miss, 1), FAR=fa / max(hits + fa, 1), CSI=hits / max(hits + miss + fa, 1),
                     freq_bias=(hits + fa) / max(hits + miss, 1), AUC=roc_auc_score(obs, score) if obs.nunique() > 1 else np.nan))
T = pd.DataFrame(rows); T.to_csv(OUT / "wp6_events.csv", index=False)
pd.set_option("display.width", 200)
print(T[T.horizon.isin([12, 24, 48, 72, 120])].round(3).to_string(index=False))
