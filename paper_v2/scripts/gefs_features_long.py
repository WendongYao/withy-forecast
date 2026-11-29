"""Issue-time GEFS matrix for the long-horizon extension (H = 336 h): same rules as gefs_features.py (latest 00Z run
with init + 6 h <= t; hourly rain = 6 h bucket / 6, end-labelled; T/RH interpolated; VPD from T, RH; SW = bucket mean),
using leads 6-150 (data/gefs) + 156-384 (data/gefs_long). Output: data/gefs_issue_matrix_long.parquet"""
import pathlib as pl, numpy as np, pandas as pd
ROOT = pl.Path(__file__).resolve().parents[2]; G1 = ROOT / "paper_v2/data/gefs"; G2 = ROOT / "paper_v2/data/gefs_long"
H = 336; LAT_H = 6; LMAX = 384
def load_runs():
    runs = {}
    for f2 in sorted(G2.glob("gefsL_*.csv")):
        d = f2.stem.split("_")[1]; f1 = G1 / f"gefs_{d}.csv"
        if not f1.exists(): continue
        x = pd.concat([pd.read_csv(f1), pd.read_csv(f2)]); w = x.pivot_table(index="lead", columns="var", values="value")
        if w.index.max() < LMAX or len(w) < LMAX // 6: continue
        L = np.arange(0, LMAX + 1); rain = np.zeros(LMAX + 1); sw = np.full(LMAX + 1, np.nan)
        for lead, row in w.iterrows():
            k = np.arange(lead - 5, lead + 1); rain[k] = max(row.get("APCP", 0.0), 0) / 6.0; sw[k] = row.get("DSWRF", np.nan)
        t = np.interp(L, w.index, w["TMP2m"] - 273.15); rh = np.interp(L, w.index, w["RH2m"])
        es = 0.6108 * np.exp(17.27 * t / (t + 237.3)); vpd = np.clip(es * (1 - rh / 100), 0, None); t[:6] = t[6]; vpd[:6] = vpd[6]
        runs[pd.Timestamp(d)] = (rain, t, vpd, sw)
    return runs
def main():
    runs = load_runs(); inits = np.array(sorted(runs))
    ts = pd.date_range(inits[0] + pd.Timedelta(hours=LAT_H), inits[-1] + pd.Timedelta(hours=LAT_H + 23), freq="h")
    out = {k: np.full((len(ts), H), np.nan, dtype="float32") for k in ["rain", "t2m", "vpd", "ssrd"]}
    pos = np.searchsorted(inits + pd.Timedelta(hours=LAT_H), ts, side="right") - 1
    for i, (t, p) in enumerate(zip(ts, pos)):
        if p < 0: continue
        init = inits[p]; o = int((t - init) / pd.Timedelta(hours=1))
        if o + H > LMAX: continue
        r, tt, v, s = runs[init]; sl = slice(o + 1, o + H + 1)
        out["rain"][i] = r[sl]; out["t2m"][i] = tt[sl]; out["vpd"][i] = v[sl]; out["ssrd"][i] = s[sl]
    M = pd.DataFrame({f"{k}_f{j+1}": out[k][:, j] for k in out for j in range(H)}); M.insert(0, "ts", ts)
    M.to_parquet(ROOT / "paper_v2/data/gefs_issue_matrix_long.parquet", index=False)
    print("issue times", len(M), "coverage", float(np.isfinite(out["rain"][:, H - 1]).mean()), "runs", len(inits))
if __name__ == "__main__":
    main()
