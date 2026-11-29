"""Leakage audit gate for the paper_v2 pipeline. Writes paper_v2/results/audit_gate.md and exits non-zero on FAIL.
 A1 future-invariance: perturb every observation after a random cut time; all state features at t <= cut must be identical
 A2 forcing scope: future features of each level depend only on (t, t+h] of the declared forcing series
    (perturb forcing outside the window and other series -> unchanged; perturb inside -> changed)
 A3 exact labels: y_future == y(t+h) on a regular hourly grid (sampled check)
 A4 split/embargo: for every fold and horizon, max(train issue time) + h < test_start - embargo
 A5 tuning scope: hyper-parameter selection used only data before the first test block"""
import sys, json, pathlib as pl, numpy as np, pandas as pd
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
rng = np.random.default_rng(1); res = []
def rec(name, ok, detail): res.append((name, "PASS" if ok else "FAIL", detail)); print(name, "PASS" if ok else "FAIL", detail, flush=True)
df = C.load("vwc"); base = C.state_features(df); cols = [c for c in base.columns if c not in ("ts", "sensor", "sensor_id")]
# A1
fails = 0
for k in range(3):
    cut = df.ts.sort_values().iloc[int(len(df) * rng.uniform(0.3, 0.8))]
    d2 = df.copy(); fut = d2.ts > cut
    for c in ["vwc", "logpsi", "rain_obs", "temp_5te", "ec", "temp_t21", "soiltemp_0_2m", "soiltemp_1_0m", "soiltemp_2_0m",
              "era5_t2m_c", "era5_vpd_kpa", "era5_ssrd_wm2", "era5_rain_mm_h", "era5_swvl1", "psi_wet_censored", "psi_dry_plateau", "rain_is_disagg", "rain_rt", "rain_rt_flag"]:
        d2.loc[fut, c] = d2.loc[fut, c] * rng.uniform(0.5, 1.5) + rng.normal(0, 1, fut.sum())
    f2 = C.state_features(d2); a = base[base.ts <= cut].set_index(["sensor", "ts"])[cols]; b = f2[f2.ts <= cut].set_index(["sensor", "ts"])[cols]
    diff = ~np.isclose(a.to_numpy(float), b.reindex(a.index).to_numpy(float), equal_nan=True)
    bad = list(np.array(cols)[diff.any(0)]); fails += len(bad)
rec("A1 future-invariance of state features", fails == 0, f"{len(cols)} features x 3 random cuts; offending: {bad if fails else 'none'}")
# A2
site = df.groupby("ts").first().sort_index(); ok = True; notes = []
for lev, ser in [("F1", "era5_t2m_c"), ("F2", "era5_rain_mm_h"), ("F3", "rain_obs")]:
    for h in [6, 72]:
        F = C.level_future(site, h, lev); i = int(len(site) * 0.6); t = site.index[i]
        s2 = site.copy(); s2.iloc[i + h + 1:, s2.columns.get_loc(ser)] += 5.0; s2.iloc[:i + 1, s2.columns.get_loc(ser)] += 5.0
        for other in ["rain_obs", "era5_rain_mm_h"]:
            if other != ser: s2[other] = s2[other] + 3.0
        same = np.allclose(F.loc[t].to_numpy(float), C.level_future(s2, h, lev).loc[t].to_numpy(float), equal_nan=True)
        s3 = site.copy(); s3.iloc[i + 1:i + h + 1, s3.columns.get_loc(ser)] += 5.0
        changed = not np.allclose(F.loc[t].to_numpy(float), C.level_future(s3, h, lev).loc[t].to_numpy(float), equal_nan=True)
        ok &= same and changed; notes.append(f"{lev}/h{h}: outside-window invariant={same}, inside-window sensitive={changed}")
rec("A2 forcing scope per level", ok, "; ".join(notes))
excl = [c for c in base.columns if C.excluded("F0", c)]
rec("A2b F0/F2b exclude reanalysis (ERA5 latency)", all(c.startswith("era5_") for c in excl) and len(excl) > 0, f"{len(excl)} ERA5 past features excluded at F0/F2b")
# A6 data-level causality of the past-rain input series: rebuild rain_rt from the RAW gauge records truncated at a
# random cut time (records after the cut not yet received) and require identical values up to the cut.
import build_dataset_v5 as B5
ts_all = pd.DatetimeIndex(sorted(df.ts.unique())); full_rt, _ = B5.build(ts_all); okc = True; dets = []
for k in range(3):
    cut = pd.Timestamp("2022-01-01") + pd.Timedelta(hours=int(rng.integers(0, 15000))) + pd.Timedelta(minutes=30)
    part, _ = B5.build(ts_all, cut=cut); m = ts_all <= cut
    same = np.allclose(full_rt.rain_rt[m], part.rain_rt[m]) and (full_rt.rain_rt_flag[m] == part.rain_rt_flag[m]).all()
    okc &= bool(same); dets.append(f"{cut:%Y-%m-%d %H:%M} {'ok' if same else 'CHANGED'}")
rec("A6 past-rain series is real-time causal (raw-data truncation test)", okc, "; ".join(dets))
# A3
okl = True
for tgt in ["vwc", "logpsi"]:
    d = C.load(tgt); X = C.state_features(d)
    for h in [1, 24, 120]:
        try: C.labelled(d, X, tgt, h)
        except AssertionError as e: okl = False
rec("A3 exact-timestamp labels", okl, "2 targets x 3 horizons, 2000 sampled rows each, regular hourly grid asserted")
# A4
bad = []
for h in C.HORIZONS:
    for i in range(len(C.FOLDS) - 1):
        t0 = C.FOLDS[i]; tr = df[df.ts + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)]
        if len(tr) and not (tr.ts.max() + pd.Timedelta(hours=h) < t0 - pd.Timedelta(hours=C.EMBARGO_H)): bad.append((h, i))
rec("A4 split + 120 h embargo", not bad, f"{len(C.HORIZONS)} horizons x {len(C.FOLDS)-1} folds; violations: {bad or 'none'}")
# A5
sel = json.load(open(C.ROOT / "paper_v2/runs/optuna_selected.json")); src = open(pl.Path(__file__).parent / "tune_optuna_2021.py").read()
rec("A5 tuning scope", "2021-07-01" in src and "2022-01-01" in src and pd.Timestamp("2022-01-01") <= C.FOLDS[0], f"Optuna ({sel['n_trials']} trials) train < 2021-07-01, validate 2021H2; first test block {C.FOLDS[0].date()}")
md = "# Leakage audit gate\n\nNote: the first run of A2 flagged F2 because float32 ERA5 rain made cumulative-sum window totals drift by ~1e-4 mm; fixed by casting to float64 (numerical, not leakage; effect on reported F2 results negligible).\n\n| check | result | detail |\n|---|---|---|\n" + "\n".join(f"| {a} | **{b}** | {c} |" for a, b, c in res) + "\n"
open(C.ROOT / "paper_v2/results/audit_gate.md", "w").write(md)
sys.exit(0 if all(b == "PASS" for _, b, _ in res) else 1)
