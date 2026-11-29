"""Generate a fully SYNTHETIC demonstration dataset with the same files, columns and time grid as the
(unreleased) Withy Beds inputs, so that the audit gate and the core pipeline run end to end without the site data.

Nothing here is derived from the monitoring data. Weather is drawn from a seeded stochastic generator
(wet/dry-day Markov chain, gamma rain amounts, seasonal and diurnal temperature, clear-sky radiation), the
five "sensors" are simple bucket models with van Genuchten retention curves, "ERA5-Land" and "GEFSv12" are
noisy, smoothed copies of the synthetic weather. Skill values obtained on these data are NOT the paper's results.

Writes (all git-ignored):
  paper_v2/data/raw_rain/rain_columns_raw.parquet   raw gauge table (local clock, start-labelled hours)
  paper_v2/data/dataset_v5.parquet                  model input table (rain_rt / rain_obs built by build_dataset_v5.build)
  paper_v2/data/gefs_issue_matrix.parquet           issue-time forecast matrix for level F2b
  paper_v2/data/DEMO_DATA.md                        marker: this directory holds synthetic data
usage: python paper_v2/demo/make_demo_data.py [--seed N] [--force]"""
import sys, argparse, pathlib as pl, numpy as np, pandas as pd

ROOT = pl.Path(__file__).resolve().parents[2]; D = ROOT / "paper_v2/data"
TZ = "Europe/London"; LAT, LON = 51.28, -0.37
GRID = pd.date_range("2020-12-11", "2023-12-04 23:00", freq="h")        # same hourly UTC grid as the paper
SENSOR_END = pd.Timestamp("2023-08-25")                                  # sensor records end before the grid does
WX = pd.date_range("2020-11-01", "2023-12-31 23:00", freq="h")           # weather incl. spin-up and GEFS leads
SENSORS = {  # name: (theta_r, theta_s, alpha [1/kPa], n, bucket depth mm, ET factor, drainage, response lag h)
    "WB1": (0.08, 0.46, 0.075, 1.35, 140, 1.00, 0.004, 4),
    "WB2": (0.10, 0.48, 0.050, 1.30, 160, 0.90, 0.003, 6),
    "WB3": (0.07, 0.44, 0.090, 1.40, 120, 1.10, 0.005, 3),
    "WB4": (0.09, 0.47, 0.060, 1.33, 150, 0.95, 0.0035, 5),
    "WB5": (0.08, 0.45, 0.070, 1.38, 130, 1.05, 0.0045, 4)}

def weather(rng):
    n = len(WX); doy = WX.dayofyear.to_numpy(); hr = WX.hour.to_numpy()
    season = np.cos(2 * np.pi * (doy - 15) / 365.25)                    # +1 mid-winter, -1 mid-summer
    days = WX.floor("D").unique(); ds = np.cos(2 * np.pi * (days.dayofyear - 15) / 365.25)
    drought = (days >= "2022-05-15") & (days <= "2022-08-31")          # a dry summer, as in many UK years
    wet = np.zeros(len(days), bool); amt = np.zeros(len(days))
    for i in range(1, len(days)):
        p = (0.62 if wet[i - 1] else 0.33) + 0.08 * ds[i] - (0.25 if drought[i] else 0)
        wet[i] = rng.random() < p
        if wet[i]:
            amt[i] = rng.gamma(0.75, 4.5 + 1.5 * ds[i]) + (rng.gamma(1.0, 8.0) if (ds[i] < -0.3 and rng.random() < 0.08) else 0)
    rain = np.zeros(n); di = {d: i for i, d in enumerate(days)}
    day_idx = np.array([di[d] for d in WX.floor("D")])
    for i in np.where(amt > 0.05)[0]:                                   # split each wet day into 1-3 storms
        h0 = np.where(day_idx == i)[0][0]; k = rng.integers(1, 4); w = rng.dirichlet(np.ones(k))
        for j in range(k):
            dur = int(rng.integers(1, 7)); st = h0 + int(rng.integers(0, 24 - dur + 1))
            prof = rng.dirichlet(np.ones(dur) * 2); rain[st:st + dur] += amt[i] * w[j] * prof
    anom = np.zeros(len(days))
    for i in range(1, len(days)): anom[i] = 0.75 * anom[i - 1] + rng.normal(0, 1.6)
    t = (10.5 - 6.5 * season + anom[day_idx] - 1.5 * wet[day_idx]
         + (3.5 - 1.5 * wet[day_idx]) * np.sin(2 * np.pi * (hr - 9) / 24) + rng.normal(0, 0.4, n))
    rh = np.clip(80 + 8 * season - 14 * np.sin(2 * np.pi * (hr - 9) / 24) + 10 * wet[day_idx] + rng.normal(0, 4, n), 25, 100)
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3)); vpd = np.clip(es * (1 - rh / 100), 0, None)
    dec = 23.44 * np.sin(np.radians(360 / 365 * (doy - 81)))
    ha = 15 * (hr - 12 + LON / 15)                                      # UTC hour -> solar hour angle
    sinel = (np.sin(np.radians(LAT)) * np.sin(np.radians(dec)) + np.cos(np.radians(LAT)) * np.cos(np.radians(dec)) * np.cos(np.radians(ha)))
    cloud = np.clip(0.75 - 0.35 * wet[day_idx] + rng.normal(0, 0.1, len(days))[day_idx], 0.15, 0.95)
    sw = np.clip(1000 * sinel, 0, None) * cloud
    return pd.DataFrame({"rain": rain, "t2m": t, "rh": rh, "vpd": vpd, "sw": sw}, index=WX)

def sensor(W, prm, rng):
    tr, ts_, a, nvg, depth, etf, kd, lag = prm
    day = W.index.floor("D"); ud = day.unique()                         # unobserved, event-to-event infiltration
    fac = pd.Series(rng.lognormal(0, 0.6, len(ud)), index=ud).reindex(day).to_numpy()   # (cracks, runoff, interception)
    r = W.rain.to_numpy() * fac; pet = (0.00045 * W.sw.to_numpy() + 0.03 * W.vpd.to_numpy()) * etf * rng.lognormal(0, 0.25, len(ud))[np.searchsorted(ud, day)]
    S = np.empty(len(W)); s = 0.6 * depth
    for i in range(len(W)):
        inf = r[i] * (1 - 0.6 * (s / depth) ** 4)                       # less infiltration when nearly saturated
        s = s + inf - pet[i] * (s / depth) ** 0.7 - kd * max(s - 0.75 * depth, 0) ** 1.3
        s = min(max(s, 0.02 * depth), depth); S[i] = s
    sm = pd.Series(S / depth, index=W.index).ewm(halflife=lag).mean()    # sensor depth smooths the response
    vwc = tr + (ts_ - tr) * (0.12 + 0.86 * sm)
    se = np.clip((vwc - tr) / (ts_ - tr), 1e-4, 1); m = 1 - 1 / nvg
    psi = (1 / a) * (se ** (-1 / m) - 1) ** (1 / nvg)                   # kPa
    return vwc, psi

def gauges(W, rng):
    """raw gauge table in the site's format: local clock, hour START labels, two gauges (E, T) with daily totals"""
    t_end = GRID[0] - pd.Timedelta(days=20) + pd.to_timedelta(np.arange(len(GRID) + 480), "h")
    r = W.rain.reindex(t_end).fillna(0).to_numpy(); n = len(r)
    utc_start = t_end - pd.Timedelta(hours=1)
    local = utc_start.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    E = np.round(r * rng.lognormal(0, 0.10, n), 1); T = np.round(r * rng.lognormal(0, 0.15, n), 1)
    stnE = np.round(r * rng.lognormal(0, 0.3, n), 1); stnT = np.round(r * rng.lognormal(0, 0.3, n), 1)
    lday = pd.DatetimeIndex(local).floor("D")
    dE = pd.Series(E).groupby(lday).transform("sum").to_numpy(); dT = pd.Series(T).groupby(lday).transform("sum").to_numpy()
    def outages(rate):
        m = np.zeros(n, bool); i = 0
        while i < n:
            if rng.random() < rate: L = int(rng.integers(6, 24 * 6)); m[i:i + L] = True; i += L
            else: i += 24
        return m
    mE, mT = outages(0.012), outages(0.015); both = outages(0.02); mE |= both; mT |= both
    E = np.where(mE, np.nan, E); T = np.where(mT, np.nan, T)
    return pd.DataFrame({"Timestamp": local, "src": "synthetic_demo", "stn_E": stnE, "stn_T": stnT,
                         "gauge_E": E, "daily_E": dE, "gauge_T": T, "daily_T": dT})

def era5(W, rng):
    rr = W.rain.rolling(3, center=True, min_periods=1).mean().shift(int(rng.integers(-1, 2))).fillna(0)
    rain = (rr * 0.85 * rng.lognormal(0, 0.35, len(W)) + 0.02 * rng.random(len(W)) * (rr > 0)).clip(lower=0)
    t = W.t2m + rng.normal(0, 0.8, len(W)); vpd = (W.vpd * rng.lognormal(0, 0.15, len(W))).clip(lower=0)
    sw = (W.sw * rng.lognormal(0, 0.15, len(W))).clip(lower=0)
    vwc, _ = sensor(W, (0.10, 0.45, 0.03, 1.35, 70, 1.0, 0.008, 2), rng)   # generic top-layer bucket for swvl1
    return pd.DataFrame({"era5_t2m_c": t, "era5_vpd_kpa": vpd, "era5_ssrd_wm2": sw, "era5_rain_mm_h": rain,
                         "era5_swvl1": vwc}, index=W.index).astype("float32")

def gefs(W, rng, H=120, LAT_H=6):
    """issue-time matrix with the same construction as scripts/gefs_features.py (00Z runs, 6 h latency,
    6-hourly rain buckets, interpolated T/RH, 6 h mean SW), forecast errors growing with lead"""
    inits = pd.date_range("2020-12-05", "2023-08-31", freq="D"); L = np.arange(151); runs = {}
    for init in inits:
        v = W.reindex(init + pd.to_timedelta(L, "h"))
        sh = int(np.round(rng.normal(0, 5)))
        tr = v.rain.shift(sh).fillna(0).to_numpy()
        err = rng.lognormal(0, 0.8 + 0.006 * L); drz = 0.3 * rng.random(151) * (rng.random(151) < 0.08)
        f = tr * err + drz
        rain = np.zeros(151); sw = np.zeros(151)
        for lead in range(6, 151, 6):
            k = np.arange(lead - 5, lead + 1); rain[k] = f[k].mean(); sw[k] = v.sw.to_numpy()[k].mean() * rng.lognormal(0, 0.2)
        t = v.t2m.to_numpy() + np.cumsum(rng.normal(0, 0.12, 151)); rh = np.clip(v.rh.to_numpy() + rng.normal(0, 6, 151), 5, 100)
        es = 0.6108 * np.exp(17.27 * t / (t + 237.3)); vpd = np.clip(es * (1 - rh / 100), 0, None)
        runs[init] = (rain, t, vpd, sw)
    ts = pd.date_range(inits[0] + pd.Timedelta(hours=LAT_H), inits[-1] + pd.Timedelta(hours=LAT_H + 23), freq="h")
    out = {k: np.full((len(ts), H), np.nan, dtype="float32") for k in ["rain", "t2m", "vpd", "ssrd"]}
    avail = inits + pd.Timedelta(hours=LAT_H); pos = np.searchsorted(avail.values, ts.values, side="right") - 1
    for i, (t, p) in enumerate(zip(ts, pos)):
        if p < 0: continue
        init = inits[p]; o = int((t - init).total_seconds() // 3600)
        if o + H > 150: continue
        r, tt, v, s = runs[init]; sl = slice(o + 1, o + H + 1)
        out["rain"][i] = r[sl]; out["t2m"][i] = tt[sl]; out["vpd"][i] = v[sl]; out["ssrd"][i] = s[sl]
    M = pd.DataFrame({f"{k}_f{j+1}": out[k][:, j] for k in out for j in range(H)}); M.insert(0, "ts", ts)
    return M

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=20261129); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    if (D / "dataset_v5.parquet").exists() and not (D / "DEMO_DATA.md").exists() and not a.force:
        sys.exit("paper_v2/data/dataset_v5.parquet exists and is not demo data; refusing to overwrite (use --force).")
    (D / "raw_rain").mkdir(parents=True, exist_ok=True)
    print("weather ...", flush=True); W = weather(rng)
    gauges(W, rng).to_parquet(D / "raw_rain/rain_columns_raw.parquet", index=False)
    E5 = era5(W, rng)
    sys.path.insert(0, str(ROOT / "paper_v2/scripts")); import build_dataset_v5 as B5
    rain, meta = B5.build(GRID, era5=E5.era5_rain_mm_h.astype("float64"))  # the paper's own rain_rt / rain_obs construction
    rain["rain_obs"] = rain.rain_obs.fillna(E5.era5_rain_mm_h.reindex(GRID) * meta["b_era5"]); rain["rain_src"] = rain.rain_src.fillna("era5_fill")
    rain["rain_is_disagg"] = (~rain.rain_src.isin(["gauge2", "gauge1"])).astype(int); rain["rain_best"] = rain.rain_obs
    print("sensors ...", flush=True); frames = []
    tsoil = {k: W.t2m.ewm(halflife=hl).mean() for k, hl in [("s02", 24), ("s10", 24 * 10), ("s20", 24 * 30)]}
    for k, (name, prm) in enumerate(SENSORS.items()):
        vwc, psi = sensor(W, prm, rng)
        f = pd.DataFrame({"vwc": vwc + rng.normal(0, 0.0015, len(W))}, index=W.index)
        psi_obs = psi * rng.lognormal(0, 0.03, len(W))
        f["psi_wet_censored"] = (psi_obs <= 10).astype(int); f["psi_dry_plateau"] = (psi_obs >= 1500).astype(int)
        f["logpsi"] = np.log10(np.clip(psi_obs, 10, 1500))
        f["temp_5te"] = W.t2m.ewm(halflife=6 + k).mean() + rng.normal(0, 0.2, len(W))
        f["temp_t21"] = W.t2m.ewm(halflife=8 + k).mean() + rng.normal(0, 0.2, len(W))
        f["ec"] = 0.15 + 1.8 * f.vwc + rng.normal(0, 0.01, len(W))
        f["soiltemp_0_2m"] = tsoil["s02"]; f["soiltemp_1_0m"] = tsoil["s10"]; f["soiltemp_2_0m"] = tsoil["s20"]
        f = f.reindex(GRID); f.index.name = "ts"
        gap = np.zeros(len(f), bool)                                     # short logger gaps + end of record
        for st in rng.integers(0, len(f) - 200, 6): gap[st:st + int(rng.integers(6, 120))] = True
        gap |= f.index > SENSOR_END
        f.loc[gap, ["vwc", "logpsi", "temp_5te", "temp_t21", "ec"]] = np.nan
        f["psi_eval_ok"] = 0 if name == "WB2" else 1                     # one sensor fails suction QC, as in the paper's protocol
        f = f.join(E5.reindex(GRID)).join(rain); f["sensor"] = name
        frames.append(f.reset_index())
    df = pd.concat(frames, ignore_index=True)
    num = df.select_dtypes("number").columns; df[num] = df[num].astype("float64")
    df["psi_eval_ok"] = df.psi_eval_ok.astype(int); df["rain_rt_flag"] = df.rain_rt_flag.astype(int)
    df.to_parquet(D / "dataset_v5.parquet", index=False)
    print("GEFS matrix ...", flush=True); gefs(W, rng).to_parquet(D / "gefs_issue_matrix.parquet", index=False)
    (D / "DEMO_DATA.md").write_text(f"Synthetic demonstration data generated by paper_v2/demo/make_demo_data.py (seed {a.seed}).\n"
                                    "Not the Withy Beds monitoring data. Results computed on these files are not the paper's results.\n")
    print(f"done: {len(df):,} rows, {df.sensor.nunique()} sensors, {GRID[0]} .. {GRID[-1]}; rain meta {meta}")

if __name__ == "__main__":
    main()
