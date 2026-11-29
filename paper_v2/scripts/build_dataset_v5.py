"""dataset_v5 = dataset_v3 sensors/ERA5 + rain rebuilt with the correct clock and timestamp convention.
Fixes relative to v3/v4:
  (1) Time zone: the raw rain columns (raw_rain/rain_columns_raw.parquet) are in local UK clock time (the spring
      DST hour is missing); v3/v4 used them as if UTC, so in BST months rain was placed 1 h late relative to the sensors,
      ERA5-Land and GEFS (all UTC). Now: localise Europe/London -> UTC.
  (2) Timestamp convention: hourly gauge totals are labelled at the START of the hour (local-day daily totals equal the
      sum of hourly values labelled 00:00-23:00: exact match 77%/58% summer/winter vs 60%/39% for 01:00-24:00; winter
      ERA5-Land lag correlation also peaks at +1 h). All rain series are converted to END-labelled UTC hours:
      value at t = rain in (t-1 h, t]. Past-rain features at issue time t therefore use rain up to t exactly
      (the v4 'conservative 1 h delay' is replaced by this explicit correction).
rain_obs (observed, used only as F3's future oracle and for figures): gauge mean; hours without an hourly gauge filled
  with the local-day daily total x k (all-period ratio) distributed by the ERA5-Land hourly pattern; else ERA5-Land x b.
rain_rt (real-time causal, used for every past-rain INPUT): gauge mean where available; for local days with gauge-outage
  hours the daily total x k_pre x (n_missing/24) is released at the end of that local day (local midnight in UTC);
  k_pre uses complete days before 2022-01-01 only; no ERA5 filling (0 mm) ; rain_rt_flag = 1 on outage hours."""
import pathlib as pl, json, numpy as np, pandas as pd
ROOT = pl.Path(__file__).resolve().parents[2]; D = ROOT / "paper_v2/data"; T_TEST = pd.Timestamp("2022-01-01"); TZ = "Europe/London"

def raw_utc(cut=None):
    r = pd.read_parquet(D / "raw_rain/rain_columns_raw.parquet")
    r = r.sort_values(["Timestamp", "src"]).drop_duplicates("Timestamp", keep="last")
    loc = pd.DatetimeIndex(r.Timestamp).tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")
    r = r.assign(local=pd.DatetimeIndex(r.Timestamp), utc_start=loc.tz_convert("UTC").tz_localize(None))
    r = r[r.utc_start.notna()].copy()
    r["t_end"] = r.utc_start + pd.Timedelta(hours=1)           # END-labelled UTC hour
    if cut is not None: r = r[r.t_end <= cut]                   # records not yet complete at 'cut' are unknown
    r = r.set_index("t_end").drop(columns=["Timestamp", "src", "utc_start"])
    r.columns = ["stnE", "stnT", "E", "dailyE", "T", "dailyT", "local"]
    grid = pd.date_range(r.index.min(), r.index.max(), freq="h"); r = r.reindex(grid)
    for g, o, s in [("E", "T", "stnE"), ("T", "E", "stnT")]:     # hourly QC (as v3)
        bad = (r[g] > 10) & (r[o].fillna(0) < 0.5) & (r[s].fillna(0) == 0); r.loc[bad, g] = np.nan
    # local calendar day of each END-labelled hour (hour (t-1,t] belongs to the local day containing t-1)
    r["lday"] = (pd.DatetimeIndex(r.index - pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert(TZ).tz_localize(None)).floor("D")
    return r

def daily_table(r):
    dE = r.dailyE.groupby(r.lday).max()
    full = pd.DataFrame({"E": r.E.groupby(r.lday).sum(min_count=23), "T": r["T"].groupby(r.lday).sum(min_count=23)}).dropna()
    return dE, full

def build(ts, cut=None, era5=None):
    r = raw_utc(cut); n = r[["E", "T"]].notna().sum(1); obs = r[["E", "T"]].mean(1)
    dE, full = daily_table(r)
    k_all = float((full.E + full["T"]).sum() / 2 / full.E.sum())
    fp = full[full.index < T_TEST]; k_pre = float((fp.E + fp["T"]).sum() / 2 / fp.E.sum())
    # ---- rain_rt (causal)
    rt = obs.where(n > 0, 0.0); flag = (n == 0).astype(int)
    nmiss = (n == 0).groupby(r.lday).sum(); R = (dE * k_pre * nmiss / 24).dropna(); R = R[R > 0]
    rel = (pd.DatetimeIndex(R.index + pd.Timedelta(days=1)).tz_localize(TZ, ambiguous=True, nonexistent="shift_forward")
           .tz_convert("UTC").tz_localize(None))                # end of the local day, in UTC
    keep = rel.isin(rt.index); rt.loc[rel[keep]] += R.to_numpy()[keep]
    out = pd.DataFrame({"rain_rt": rt, "rain_rt_flag": flag})
    meta = {"k_all": k_all, "k_pre": k_pre, "n_complete_days_pre2022": int(len(fp)), "daily_releases": int(len(R))}
    if era5 is not None:                                        # ---- rain_obs (oracle / figures)
        era = era5.reindex(r.index); eday = era.groupby(r.lday).transform("sum")
        w = (era / eday).where(eday >= 0.1, 1 / 24); dEh = r.lday.map(dE)
        disagg = dEh * k_all * w
        both = obs.notna() & era.notna(); b = float(obs[both].sum() / era[both].sum())
        src = np.where(n == 2, "gauge2", np.where(n == 1, "gauge1", np.where(disagg.notna(), "daily_disagg", np.where(era.notna(), "era5_fill", "missing"))))
        out["rain_obs"] = obs.where(n > 0, disagg).where((n > 0) | disagg.notna(), era * b); out["rain_src"] = src
        out["rain_gaugeE"] = r.E; out["rain_gaugeT"] = r["T"]; meta["b_era5"] = b
    out = out.reindex(ts)
    out["rain_rt"] = out.rain_rt.fillna(0.0); out["rain_rt_flag"] = out.rain_rt_flag.fillna(1).astype(int)
    return out, meta

def main():
    df = pd.read_parquet(D / "dataset_v3.parquet").drop(columns=["rain_obs", "rain_src", "rain_gaugeE", "rain_gaugeT", "rain_is_disagg", "rain_best"], errors="ignore")
    ts = pd.DatetimeIndex(sorted(df.ts.unique())); era5 = df[df.sensor == "WB1"].set_index("ts")["era5_rain_mm_h"].sort_index()
    rain, meta = build(ts, era5=era5)
    rain["rain_obs"] = rain.rain_obs.fillna(era5.reindex(ts) * meta["b_era5"]); rain["rain_src"] = rain.rain_src.fillna("era5_fill")
    rain["rain_is_disagg"] = (~rain.rain_src.isin(["gauge2", "gauge1"])).astype(int); rain["rain_best"] = rain.rain_obs
    df = df.merge(rain, left_on="ts", right_index=True, how="left")
    df.to_parquet(D / "dataset_v5.parquet", index=False)
    s = df[df.sensor == "WB1"].set_index("ts").sort_index()
    yr = s.groupby(s.index.year)[["rain_obs", "rain_rt", "era5_rain_mm_h"]].sum().round(0)
    te = s[(s.index >= T_TEST) & (s.index < "2023-10-01")]
    meta.update(flag_share_test=round(float(te.rain_rt_flag.mean()), 4))
    g = s.rain_obs.where(s.rain_src.isin(["gauge1", "gauge2"])); summer = (s.index.month >= 4) & (s.index.month <= 9)
    lag = {}
    for nm, m in [("summer", summer), ("winter", ~summer)]:
        lag[nm] = {L: round(float(pd.concat([g[m], s.era5_rain_mm_h.shift(-L)[m]], axis=1).dropna().corr().iloc[0, 1]), 3) for L in [-1, 0, 1]}
    meta["corr_gauge_vs_era5_by_lead"] = lag
    json.dump(meta, open(D / "rain_v5_meta.json", "w"), indent=1)
    srcs = pd.crosstab(s.index.year, s.rain_src)
    with open(D / "qc_rain_v5.md", "w") as f:
        f.write("# rain v5 (UTC, end-labelled)\n\n" + json.dumps(meta) + "\n\n## Annual totals (mm)\n\n" + yr.to_markdown() + "\n\n## Hours by source\n\n" + srcs.to_markdown() + "\n")
    print(open(D / "qc_rain_v5.md").read())

if __name__ == "__main__":
    main()
