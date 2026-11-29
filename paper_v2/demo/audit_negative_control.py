"""Negative control for the leakage audit: adds one deliberately leaky state feature (a CENTRED 24 h rolling mean
of VWC, which looks 12 h into the future) and re-runs check A1. The check must FAIL and name that feature;
this shows the gate is not passing vacuously. Exit code 0 when the leak is detected, 1 otherwise."""
import sys, pathlib as pl, numpy as np
sys.path.insert(0, str(pl.Path(__file__).resolve().parents[1] / "scripts")); import ladder_core as C

_orig = C.state_features
def leaky_state_features(df):
    F = _orig(df)
    leak = df.sort_values(["sensor", "ts"]).groupby("sensor").vwc.transform(lambda x: x.rolling(24, center=True, min_periods=1).mean())
    return F.merge(df.assign(vwc_centred24h=leak)[["sensor", "ts", "vwc_centred24h"]], on=["sensor", "ts"])

rng = np.random.default_rng(1); df = C.load("vwc"); base = leaky_state_features(df)
cols = [c for c in base.columns if c not in ("ts", "sensor", "sensor_id")]
cut = df.ts.sort_values().iloc[int(len(df) * 0.5)]; d2 = df.copy(); fut = d2.ts > cut
d2.loc[fut, "vwc"] = d2.loc[fut, "vwc"] * 1.2 + rng.normal(0, 0.01, fut.sum())
f2 = leaky_state_features(d2)
a = base[base.ts <= cut].set_index(["sensor", "ts"])[cols]; b = f2[f2.ts <= cut].set_index(["sensor", "ts"])[cols]
diff = ~np.isclose(a.to_numpy(float), b.reindex(a.index).to_numpy(float), equal_nan=True)
bad = [str(c) for c in np.array(cols)[diff.any(0)]]
print("A1 with an injected centred-window feature:", "FAIL (leak detected)" if bad else "PASS (leak NOT detected)", "| offending:", bad)
sys.exit(0 if bad == ["vwc_centred24h"] else 1)
