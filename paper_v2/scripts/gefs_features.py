"""Build the GEFS issue-time matrix used by forcing level F2b.
For each hourly issue time t: latest 00Z GEFS ensemble-mean run with init + 6 h (assumed latency) <= t.
Hourly forecast at valid time t+j (j=1..H): rain = APCP(6h bucket containing it)/6; T2m, RH2m linearly
interpolated between 6-hourly leads; VPD from T,RH; SW radiation = 6h-average DSWRF of the bucket.
Output: paper_v2/data/gefs_issue_matrix.parquet (ts, rain_f1..rain_fH, t2m_f*, vpd_f*, ssrd_f*)"""
import pathlib as pl, numpy as np, pandas as pd
ROOT = pl.Path(__file__).resolve().parents[2]; G = ROOT / "paper_v2/data/gefs"; H = 120; LAT_H = 6

def load_runs():
    fs = sorted(G.glob("gefs_*.csv")); runs = {}
    for f in fs:
        d = pd.read_csv(f)
        if d.empty: continue
        w = d.pivot_table(index="lead", columns="var", values="value")
        init = pd.Timestamp(str(d.init.iloc[0]))
        L = np.arange(0, 151)
        rain = np.zeros(151); sw = np.zeros(151)
        for lead, row in w.iterrows():            # bucket (lead-6, lead]
            k = np.arange(lead - 5, lead + 1)
            rain[k] = max(row.get("APCP", 0.0), 0) / 6.0; sw[k] = row.get("DSWRF", np.nan)
        t = np.interp(L, w.index, w["TMP2m"] - 273.15) if "TMP2m" in w else np.full(151, np.nan)
        rh = np.interp(L, w.index, w["RH2m"]) if "RH2m" in w else np.full(151, np.nan)
        es = 0.6108 * np.exp(17.27 * t / (t + 237.3)); vpd = np.clip(es * (1 - rh / 100), 0, None)
        t[:6] = t[6]; vpd[:6] = vpd[6]
        runs[init] = (rain, t, vpd, sw)
    return runs

def main():
    runs = load_runs(); inits = np.array(sorted(runs))
    ts = pd.date_range(inits[0] + pd.Timedelta(hours=LAT_H), inits[-1] + pd.Timedelta(hours=LAT_H + 23), freq="h")
    out = {k: np.full((len(ts), H), np.nan, dtype="float32") for k in ["rain", "t2m", "vpd", "ssrd"]}
    avail = inits + pd.Timedelta(hours=LAT_H)
    pos = np.searchsorted(avail, ts, side="right") - 1
    for i, (t, p) in enumerate(zip(ts, pos)):
        if p < 0: continue
        init = inits[p]; o = int((t - init) / pd.Timedelta(hours=1))
        if o + H > 150: continue
        r, tt, v, s = runs[init]; sl = slice(o + 1, o + H + 1)
        out["rain"][i] = r[sl]; out["t2m"][i] = tt[sl]; out["vpd"][i] = v[sl]; out["ssrd"][i] = s[sl]
    cols = {f"{k}_f{j+1}": out[k][:, j] for k in out for j in range(H)}
    M = pd.DataFrame(cols); M.insert(0, "ts", ts)
    M.to_parquet(ROOT / "paper_v2/data/gefs_issue_matrix.parquet", index=False)
    print("issue times", len(M), "coverage", float(np.isfinite(out["rain"][:, 0]).mean()), "runs", len(inits), inits[0], inits[-1])

if __name__ == "__main__":
    main()
