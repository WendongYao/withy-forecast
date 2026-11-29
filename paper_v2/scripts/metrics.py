"""Forecast verification metrics: RMSE/MSE skill vs persistence, KGE, bias, Diebold-Mariano (HAC), block bootstrap."""
import numpy as np, pandas as pd
from scipy import stats

def kge(y, yhat):
    r = np.corrcoef(y, yhat)[0, 1]; a = np.std(yhat) / np.std(y); b = np.mean(yhat) / np.mean(y)
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)

def summary(P):
    e = P.y_pred - P.y_future; ep = P.y_now - P.y_future
    rm, rp = np.sqrt((e ** 2).mean()), np.sqrt((ep ** 2).mean())
    ss = 1 - ((P.y_future - P.y_future.mean()) ** 2).sum()
    return dict(n=len(P), rmse=rm, rmse_pers=rp, rmse_skill=1 - rm / rp, mse_skill=1 - (rm / rp) ** 2,
                bias=e.mean(), kge=kge(P.y_future.values, P.y_pred.values),
                r2=1 - (e ** 2).sum() / ((P.y_future - P.y_future.mean()) ** 2).sum(),
                r2_pers=1 - (ep ** 2).sum() / ((P.y_future - P.y_future.mean()) ** 2).sum())

def dm_test(P, h):
    """Diebold-Mariano on squared-error loss differential (model - persistence), pooled over sensors by
    averaging across sensors at each issue time; Newey-West HAC with lag = h (overlapping forecasts)."""
    d = ((P.y_pred - P.y_future) ** 2 - (P.y_now - P.y_future) ** 2)
    d = d.groupby(P.ts).mean().sort_index().to_numpy()
    n = len(d); dbar = d.mean(); dc = d - dbar
    L = max(int(h), 1); gamma0 = (dc @ dc) / n; s = gamma0
    for k in range(1, min(L, n - 1) + 1):
        s += 2 * (1 - k / (L + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = dbar / np.sqrt(s / n)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))

def block_bootstrap_skill(P, B=1000, seed=0, block="W"):
    rng = np.random.default_rng(seed)
    g = P.assign(sm=(P.y_pred - P.y_future) ** 2, sp=(P.y_now - P.y_future) ** 2, blk=P.ts.dt.to_period(block)).groupby("blk")[["sm", "sp"]].sum()
    sm, sp = g.sm.to_numpy(), g.sp.to_numpy(); idx = rng.integers(0, len(g), (B, len(g)))
    bs = 1 - np.sqrt(sm[idx].sum(1) / sp[idx].sum(1))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
