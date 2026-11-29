"""dataset_v3 = dataset_v2 with rain rebuilt from raw gauge columns.
rain_obs (hourly, mm):
  1. hourly gauges E12160 & 285630TP ("Weather Station - * (Hourly)"); QC: an hour >10 mm on one gauge is set
     to NaN if the other gauge <0.5 mm AND that gauge's own sub-hourly snapshot ("STN-* (1)") is 0.
  2. mean of available gauges (src = gauge2 / gauge1)
  3. no hourly gauge: daily E12160 total x k (k = mean-gauge/E ratio on common complete days), distributed with
     the ERA5-Land hourly pattern of that day (uniform if ERA5 day total < 0.1 mm) -> src = daily_disagg
  4. nothing: ERA5-Land hourly x b (b = gauge-mean/ERA5 ratio on common hours) -> src = era5_fill
"""
import sys, pathlib as pl, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
ROOT = pl.Path(__file__).resolve().parents[2]
D = ROOT / "paper_v2/data"

def rebuild_rain(era5):
    r = pd.read_parquet(D / "raw_rain/rain_columns_raw.parquet")
    r = r.sort_values(["Timestamp", "src"]).drop_duplicates("Timestamp", keep="last").set_index("Timestamp").drop(columns="src")
    r.columns = ["stnE", "stnT", "E", "dailyE", "T", "dailyT"]
    idx = pd.date_range(r.index.min(), r.index.max(), freq="h")
    r = r.reindex(idx)
    qc = {}
    for g, o, s in [("E", "T", "stnE"), ("T", "E", "stnT")]:
        bad = (r[g] > 10) & (r[o].fillna(0) < 0.5) & (r[s].fillna(0) == 0)
        qc[g] = [str(t) for t in r.index[bad]]
        r.loc[bad, g] = np.nan
    n = r[["E", "T"]].notna().sum(1)
    obs = r[["E", "T"]].mean(1)
    day = r.index.floor("D")
    full = pd.DataFrame({"E": r.E.groupby(day).sum(min_count=24), "T": r["T"].groupby(day).sum(min_count=24)}).dropna()
    k = float((full.E + full["T"]).sum() / 2 / full.E.sum())
    era = era5.reindex(r.index)
    eday = era.groupby(day).transform("sum")
    dailyE = r.dailyE.groupby(day).transform("max")
    w = (era / eday).where(eday >= 0.1, 1 / 24)
    disagg = dailyE * k * w
    both = obs.notna() & era.notna()
    b = float(obs[both].sum() / era[both].sum())
    src = np.where(n == 2, "gauge2", np.where(n == 1, "gauge1", np.where(disagg.notna(), "daily_disagg", np.where(era.notna(), "era5_fill", "missing"))))
    rain = obs.where(n > 0, disagg).where((n > 0) | disagg.notna(), era * b)
    out = pd.DataFrame({"rain_obs": rain, "rain_src": src, "rain_gaugeE": r.E, "rain_gaugeT": r["T"]})
    meta = {"k_daily_to_mean": k, "b_era5_to_mean": b, "qc_removed": qc}
    return out, meta

def main():
    df = pd.read_parquet(D / "dataset_v2.parquet")
    era5 = df[df.sensor == "WB1"].set_index("ts")["era5_rain_mm_h"]
    rain, meta = rebuild_rain(era5)
    df = df.drop(columns=["rain_best", "rain_is_disagg"]).merge(rain, left_on="ts", right_index=True, how="left")
    df["rain_obs"] = df["rain_obs"].fillna(df["era5_rain_mm_h"] * meta["b_era5_to_mean"])
    df["rain_src"] = df["rain_src"].fillna("era5_fill")
    df["rain_is_disagg"] = (~df.rain_src.isin(["gauge2", "gauge1"])).astype(int)
    df["rain_best"] = df["rain_obs"]  # name used by downstream scripts
    df.to_parquet(D / "dataset_v3.parquet", index=False)
    s = df[df.sensor == "WB1"].set_index("ts")
    yr = s.groupby(s.index.year).agg(rain_obs=("rain_obs", "sum"), era5=("era5_rain_mm_h", "sum"))
    srcs = pd.crosstab(s.index.year, s.rain_src)
    json.dump(meta, open(D / "rain_v3_meta.json", "w"), indent=1)
    with open(D / "qc_rain_v3.md", "w") as f:
        f.write("# rain_obs v3\n\n" + json.dumps({k: v for k, v in meta.items() if k != 'qc_removed'}) + "\n\nQC removed: " + json.dumps(meta["qc_removed"]) +
                "\n\n## Annual totals (mm)\n\n" + yr.round(0).to_markdown() + "\n\n## Hours by source\n\n" + srcs.to_markdown() + "\n")
        hh = s[["rain_obs", "era5_rain_mm_h"]].dropna()
        f.write(f"\ncorr(rain_obs, era5): hourly {hh.corr().iloc[0,1]:.3f}, daily {hh.resample('D').sum().corr().iloc[0,1]:.3f}\n")
    print(open(D / "qc_rain_v3.md").read())


def add_psi_flags():
    """sensor-level suction QC (applied uniformly):
    dropout rate = number of valid->missing transitions per 1000 valid hours; > 50 -> psi_eval_ok = 0
    dry plateau = hours inside a >=72h window with logpsi range < 0.03 and logpsi > 2.3"""
    df = pd.read_parquet(D / "dataset_v3.parquet")
    rows = []
    out = []
    for sid, g in df.groupby("sensor"):
        g = g.sort_values("ts").copy()
        v = g.logpsi.notna()
        drops = int((v.astype(int).diff() == -1).sum())
        rate = drops / max(v.sum(), 1) * 1000
        rng = g.logpsi.rolling(72, min_periods=60).max() - g.logpsi.rolling(72, min_periods=60).min()
        plateau = ((rng < 0.03) & (g.logpsi.rolling(72, min_periods=60).min() > 2.3)).astype(int)
        g["psi_dry_plateau"] = plateau
        g["psi_eval_ok"] = int(rate <= 50)
        rows.append(dict(sensor=sid, psi_valid_frac=round(v.mean(), 3), dropouts=drops, dropouts_per_1000h=round(rate, 1),
                         dry_plateau_frac=round(plateau[v].mean(), 3), psi_eval_ok=int(rate <= 50)))
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df.to_parquet(D / "dataset_v3.parquet", index=False)
    t = pd.DataFrame(rows)
    with open(D / "qc_suction_v3.md", "w") as f:
        f.write("# Suction sensor QC (v3)\n\n" + t.to_markdown(index=False) + "\n")
    print(t.to_string(index=False))

if __name__ == "__main__":
    main()
    add_psi_flags()
