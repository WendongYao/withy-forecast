"""Build GEFS *ensemble* issue-time features for forcing level F2e (= F2b + ensemble spread / exceedance probabilities).
Same issue rule as gefs_features.py: latest 00Z run with init + 6 h <= t. For every issue time t and window
(t, t+k], k in K, from the 31 members (gec00, gep01-30): std, 10th/90th percentile of window rain total, and the
fraction of members exceeding 2/5/10/20 mm. Columns are named ens_<stat>_k<k>; F2e uses only k <= h.
Output: paper_v2/data/gefs_ens_matrix.parquet"""
import pathlib as pl, numpy as np, pandas as pd
ROOT = pl.Path(__file__).resolve().parents[2]; G = ROOT / "paper_v2/data/gefs_members"; LAT_H = 6
K = [6, 12, 24, 48, 72, 120]; THR = [2, 5, 10, 20]

def load_runs():
    runs = {}
    for f in sorted(G.glob("gefsm_*.csv")):
        d = pd.read_csv(f)
        if d.empty: continue
        w = d.pivot_table(index="member", columns="lead", values="value")
        if w.shape[0] < 25: continue                      # require >= 25 of 31 members
        rain = np.zeros((w.shape[0], 151))
        for lead in w.columns:
            rain[:, lead - 5:lead + 1] = np.clip(w[lead].to_numpy()[:, None], 0, None) / 6.0
        rain = np.nan_to_num(rain); runs[pd.Timestamp(str(d.init.iloc[0]))] = np.cumsum(rain, axis=1)   # cs[:, j] = sum of hourly rain[1..j]; rain[j] = hour (j-1, j]
    return runs

def main():
    runs = load_runs(); inits = np.array(sorted(runs))
    ts = pd.date_range(inits[0] + pd.Timedelta(hours=LAT_H), inits[-1] + pd.Timedelta(hours=LAT_H + 23), freq="h")
    pos = np.searchsorted(inits + pd.Timedelta(hours=LAT_H), ts, side="right") - 1
    cols = {f"ens_{s}_k{k}": np.full(len(ts), np.nan, dtype="float32") for k in K for s in ["std", "q10", "q90"] + [f"p{t}" for t in THR]}
    for i, (t, p) in enumerate(zip(ts, pos)):
        if p < 0: continue
        init = inits[p]; o = int((t - init) / pd.Timedelta(hours=1)); cs = runs[init]
        assert o >= LAT_H, "issue-time rule violated (run not yet available)"
        for k in K:
            if o + k > 150: continue
            tot = cs[:, o + k] - cs[:, o]                 # = sum rain[o+1..o+k] (same hours as F2b rain_f1..rain_fk)
            cols[f"ens_std_k{k}"][i] = tot.std(); cols[f"ens_q10_k{k}"][i] = np.quantile(tot, 0.1); cols[f"ens_q90_k{k}"][i] = np.quantile(tot, 0.9)
            for th in THR: cols[f"ens_p{th}_k{k}"][i] = (tot > th).mean()
    M = pd.DataFrame(cols); M.insert(0, "ts", ts)
    M.to_parquet(ROOT / "paper_v2/data/gefs_ens_matrix.parquet", index=False)
    print("issue times", len(M), "runs", len(inits), inits[0], inits[-1], "coverage k72", float(np.isfinite(M.ens_std_k72).mean()))

if __name__ == "__main__":
    main()
