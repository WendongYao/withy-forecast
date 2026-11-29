"""Figure 1: site data overview (daily rain gauge vs ERA5, VWC, suction, ERA5 swvl1)."""
import pathlib as pl, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
ROOT = pl.Path(__file__).resolve().parents[2]
d = pd.read_parquet(ROOT / "paper_v2/data/dataset_v5.parquet")
d = d[d.ts < "2023-09-01"]
COL = {"WB1": "#2a78d6", "WB2": "#eb6834", "WB3": "#1baf7a", "WB4": "#eda100", "WB5": "#e87ba4"}
LS = {"WB1": "-", "WB2": "--", "WB3": "-", "WB4": "-.", "WB5": ":"}
s = d[d.sensor == "WB1"].set_index("ts")
fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4, 1.4, 0.9]))
rd = s.rain_obs.resample("D").sum(); ed = s.era5_rain_mm_h.resample("D").sum()
ax[0].bar(rd.index, rd.values, width=1.0, color="#2a78d6", label="Gauge mean (rain_obs)")
ax[0].plot(ed.index, ed.values, color="#555", lw=0.8, label="ERA5-Land")
ax[0].set_ylabel("Rain (mm d$^{-1}$)"); ax[0].legend(frameon=False, fontsize=8, loc="upper left")
for sid, g in d.groupby("sensor"):
    g = g.set_index("ts")
    ax[1].plot(g.vwc.resample("D").median(), color=COL[sid], ls=LS[sid], lw=1.2, label=sid)
    ps = g.logpsi.where(g.psi_eval_ok == 1).resample("D").median()
    if g.psi_eval_ok.iloc[0] == 1:
        ax[2].plot(ps, color=COL[sid], ls=LS[sid], lw=1.2, label=sid)
    else:
        ax[2].plot(g.logpsi.resample("D").median(), color=COL[sid], ls=LS[sid], lw=0.8, alpha=0.5, label=f"{sid} (excluded, QC)")
ax[1].set_ylabel("VWC (m$^3$ m$^{-3}$)"); ax[1].legend(frameon=False, fontsize=8, ncol=5, loc="lower left")
ax[2].axhline(1.0, color="#999", lw=0.8, ls=":"); ax[2].text(pd.Timestamp("2020-12-15"), 1.03, "wet-end sensor limit (≈ −10 kPa)", fontsize=7, color="#666")
ax[2].set_ylabel("Suction log$_{10}$(−ψ, kPa)"); ax[2].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
ax[3].plot(s.era5_swvl1.resample("D").mean(), color="#555", lw=1.2)
ax[3].set_ylabel("ERA5-Land swvl1")
for a in ax:
    a.axvspan(pd.Timestamp("2022-05-15"), pd.Timestamp("2022-10-31"), color="#eda100", alpha=0.10, lw=0)
    a.axvline(pd.Timestamp("2022-01-01"), color="#333", lw=0.8, ls="--")
    for sp in ["top", "right"]: a.spines[sp].set_visible(False)
    a.grid(axis="y", color="#eee", lw=0.6)
ax[0].text(pd.Timestamp("2022-01-08"), ax[0].get_ylim()[1] * 0.85, "test period starts →", fontsize=7.5)
ax[0].text(pd.Timestamp("2022-05-20"), ax[0].get_ylim()[1] * 0.6, "2022 drought", fontsize=7.5, color="#8a5d00")
ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
[a_.set_title(f"({chr(97 + k)})", loc="left", fontsize=10) for k, a_ in enumerate(ax)]
fig.tight_layout(); fig.savefig(ROOT / "paper_v2/results/fig1_data_overview.png", dpi=200, bbox_inches="tight"); fig.savefig(ROOT / "paper_v2/results/fig1_data_overview.pdf", bbox_inches="tight")
print("ok")
