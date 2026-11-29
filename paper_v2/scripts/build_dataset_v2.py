"""paper_v2: build unified hourly dataset 2020-12 -> 2023-12 (VWC + suction targets).
- base: processed/withy_202012_202303.parquet (covers 2020-12-11..2023-12-04)
- ERA5-Land hourly (3x3 box mean) rebuilt from data/era5_raw for the full period
- rain_best: site rain; hours flagged daily_uniform are re-disaggregated with the ERA5 hourly pattern
- suction QC: Hampel despike on log10 suction; wet-end censoring flag (psi > -10 kPa)
Output: paper_v2/data/dataset_v2.parquet
"""
import glob, pathlib as pl, numpy as np, pandas as pd, xarray as xr, warnings
warnings.filterwarnings("ignore")
ROOT = pl.Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_v2" / "data"; OUT.mkdir(parents=True, exist_ok=True)

def load_era5():
    frames = {}
    for g in ["g1", "g2", "g3", "g4"]:
        parts = []
        for f in sorted(glob.glob(str(ROOT / f"data/era5_raw/era5l_*_{g}_*/*.nc"))):
            ds = xr.open_dataset(f)
            tname = [c for c in ds.coords if "time" in c][0]
            df = ds.mean(dim=["latitude", "longitude"]).to_dataframe()
            df.index.name = "ts"
            parts.append(df[[v for v in ds.data_vars]])
        frames[g] = pd.concat(parts).sort_index()
        frames[g] = frames[g][~frames[g].index.duplicated()]
    e = pd.concat(frames.values(), axis=1)
    e.index = pd.to_datetime(e.index)
    e = e.asfreq("h")
    hr = e.index.hour
    def deacc(s):  # ERA5-Land accumulations reset at 00 UTC; value at 01 = first hour
        d = s.diff()
        d[hr == 1] = s[hr == 1]
        return d.clip(lower=0)
    out = pd.DataFrame(index=e.index)
    out["era5_rain_mm_h"] = deacc(e["tp"]) * 1000.0
    out["era5_ssrd_wm2"] = deacc(e["ssrd"]) / 3600.0
    out["era5_t2m_c"] = e["t2m"] - 273.15
    td = e["d2m"] - 273.15
    es = 0.6108 * np.exp(17.27 * out["era5_t2m_c"] / (out["era5_t2m_c"] + 237.3))
    ea = 0.6108 * np.exp(17.27 * td / (td + 237.3))
    out["era5_vpd_kpa"] = (es - ea).clip(lower=0)
    out["era5_wind_ms"] = np.hypot(e["u10"], e["v10"])
    for k in ["swvl1", "swvl2", "swvl3", "swvl4"]:
        out[f"era5_{k}"] = e[k]
    return out

def hampel(x, w=7, k=5.0):
    med = x.rolling(w, center=True, min_periods=3).median()
    mad = (x - med).abs().rolling(w, center=True, min_periods=3).median() * 1.4826
    bad = (x - med).abs() > k * mad.clip(lower=0.02)
    return x.mask(bad), bad

def main():
    d = pd.read_parquet(ROOT / "processed/withy_202012_202303.parquet")
    d["ts"] = d["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    era = load_era5()
    # site-level rain (same for all sensors)
    site = (d.sort_values("ts").groupby("ts")[["rain_mm_h", "rain_source"]].first())
    site = site.reindex(pd.date_range(d.ts.min(), d.ts.max(), freq="h"))
    site = site.join(era, how="left")
    daily_flag = site["rain_source"].fillna("").str.contains("daily")
    day = site.index.floor("D")
    site_day_tot = site["rain_mm_h"].groupby(day).transform("sum")
    era_day_tot = site["era5_rain_mm_h"].groupby(day).transform("sum")
    w = site["era5_rain_mm_h"] / era_day_tot.replace(0, np.nan)
    redistributed = (w * site_day_tot).where(era_day_tot > 0.05, site["rain_mm_h"])
    site["rain_best"] = np.where(daily_flag, redistributed, site["rain_mm_h"])
    site["rain_best"] = site["rain_best"].fillna(site["era5_rain_mm_h"])  # small gaps
    site["rain_is_disagg"] = daily_flag.astype(int)
    site.index.name = "ts"

    rows = []
    for sid, g in d.groupby("sensor"):
        g = g.set_index("ts").sort_index()
        g = g[~g.index.duplicated()].reindex(site.index)
        g["sensor"] = sid
        v = g["vwc"].where(g["vwc"].between(0.01, 0.7))
        psi = g["press"].where(g["press"] < -1)  # kPa, negative
        logpsi = np.log10(-psi)
        logpsi_c, spike = hampel(logpsi)
        g["vwc"] = v
        g["logpsi"] = logpsi_c
        g["psi_kpa"] = -(10 ** logpsi_c)
        g["psi_spike_removed"] = spike.astype(int)
        g["psi_wet_censored"] = (g["psi_kpa"] > -10).astype(float).where(g["psi_kpa"].notna())
        rows.append(g.drop(columns=["rain_mm_h", "rain_source", "is_raining", "press"], errors="ignore"))
    df = pd.concat(rows).reset_index().rename(columns={"index": "ts"})
    df = df.merge(site.reset_index(), on="ts", how="left")
    df.to_parquet(OUT / "dataset_v2.parquet", index=False)

    # QC summary
    q = df.groupby("sensor").agg(n=("ts", "size"), vwc_valid=("vwc", "count"), logpsi_valid=("logpsi", "count"),
                                 spikes=("psi_spike_removed", "sum"), wet_censored=("psi_wet_censored", "mean"))
    yr = site.groupby(site.index.year).agg(rain_site=("rain_mm_h", "sum"), rain_best=("rain_best", "sum"),
                                           era5=("era5_rain_mm_h", "sum"), disagg_h=("rain_is_disagg", "sum"))
    with open(OUT / "qc_summary_v2.md", "w") as f:
        f.write("# dataset_v2 QC\n\n" + q.round(3).to_markdown() + "\n\n## Annual rain (mm)\n\n" + yr.round(0).to_markdown() + "\n")
        hourly_corr = site[["rain_best", "era5_rain_mm_h"]].dropna()
        f.write(f"\nhourly corr(rain_best, era5) = {hourly_corr.corr().iloc[0,1]:.3f}; "
                f"daily corr = {hourly_corr.resample('D').sum().corr().iloc[0,1]:.3f}\n")
    print(open(OUT / "qc_summary_v2.md").read())

if __name__ == "__main__":
    main()
