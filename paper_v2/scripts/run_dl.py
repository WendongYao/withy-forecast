"""WP4 GPU baselines: seq2seq LSTM and TiDE-style MLP, multi-horizon delta outputs, same rolling-origin folds.
Leakage: past window ends at t; future covariates over (t, t+120] per forcing level (F0: calendar only);
training issue times need t + 120 h < test_start - 120 h embargo; early stopping on the LAST 60 days of the training
window (separated by 120 h), never on the test block. Normalisation statistics from training rows only.
usage: run_dl.py <targets> <levels> <archs> <seeds> [max_epochs]"""
import os, sys, time, pathlib as pl, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/dl/preds"; OUT.mkdir(parents=True, exist_ok=True)
HZ = [1, 6, 12, 24, 48, 72, 120]; HMAX = 120; L = 168; DEV = "cuda" if torch.cuda.is_available() else "cpu"
PAST = ["vwc", "logpsi", "rain_rt", "temp_5te", "ec", "soiltemp_0_2m", "psi_wet_censored"]
PAST_ERA = ["era5_rain_mm_h", "era5_t2m_c", "era5_vpd_kpa", "era5_ssrd_wm2"]

def future_cov(site, level):
    """(T x HMAX x Fc) future covariates for each hourly issue time on the site grid"""
    T = len(site); idx = np.arange(T)[:, None] + np.arange(1, HMAX + 1)[None, :]; ok = idx < T; idx = np.clip(idx, 0, T - 1)
    tt = site.index; cal = np.stack([np.sin(2 * np.pi * tt.hour / 24), np.cos(2 * np.pi * tt.hour / 24),
                                     np.sin(2 * np.pi * tt.dayofyear / 365.25), np.cos(2 * np.pi * tt.dayofyear / 365.25)], 1)
    feats = [cal[idx]]
    if level in ("F1", "F2", "F3"):
        met = site[["era5_t2m_c", "era5_vpd_kpa", "era5_ssrd_wm2"]].to_numpy()
        feats.append(met[idx])
        if level == "F2": feats.append(site[["era5_rain_mm_h"]].fillna(0).to_numpy()[idx])
        if level == "F3": feats.append(site[["rain_obs"]].fillna(0).to_numpy()[idx])
    if level == "F2b":
        M = pd.read_parquet(C.ROOT / "paper_v2/data/gefs_issue_matrix.parquet").set_index("ts").reindex(site.index)
        g = np.stack([M[[f"{k}_f{j}" for j in range(1, HMAX + 1)]].to_numpy() for k in ["rain", "t2m", "vpd", "ssrd"]], -1)
        feats.append(g)
    F = np.concatenate(feats, -1).astype("float32"); F[~ok] = 0
    return F

class LSTM2(nn.Module):
    def __init__(s, fp, ff, ns, hid=64, drop=0.1):
        super().__init__(); s.emb = nn.Embedding(ns, 8)
        s.enc = nn.LSTM(fp + 8, hid, batch_first=True); s.dec = nn.LSTM(ff + 8, hid, batch_first=True)
        s.drop = nn.Dropout(drop); s.head = nn.Linear(hid, 1)
    def forward(s, xp, xf, sid):
        e = s.emb(sid); _, (h, c) = s.enc(torch.cat([xp, e[:, None].expand(-1, xp.shape[1], -1)], -1))
        o, _ = s.dec(torch.cat([xf, e[:, None].expand(-1, xf.shape[1], -1)], -1), (h, c))
        return s.head(s.drop(o[:, [k - 1 for k in HZ]])).squeeze(-1)

class TiDE(nn.Module):
    def __init__(s, fp, ff, ns, hid=256, drop=0.1):
        super().__init__(); s.emb = nn.Embedding(ns, 8)
        s.fp = nn.Linear(fp, 4); s.ff = nn.Linear(ff, 4)
        d = L * 4 + HMAX * 4 + 8
        blk = lambda i, o: nn.Sequential(nn.Linear(i, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, o))
        s.b1 = blk(d, hid); s.s1 = nn.Linear(d, hid); s.b2 = blk(hid, hid); s.out = nn.Linear(hid, len(HZ)); s.ln = nn.LayerNorm(hid)
    def forward(s, xp, xf, sid):
        z = torch.cat([s.fp(xp).flatten(1), s.ff(xf).flatten(1), s.emb(sid)], 1)
        h = s.ln(s.b1(z) + s.s1(z)); h = s.ln(s.b2(h) + h); return s.out(h)

def build(tgt, level):
    df = C.load(tgt); site = df.groupby("ts").first().sort_index()
    sensors = sorted(df.sensor.unique()); cols = PAST + ([] if level in ("F0", "F2b") else PAST_ERA)
    T = len(site); P = np.zeros((len(sensors), T, len(cols) + 2), "float32"); Y = np.full((len(sensors), T), np.nan, "float32")
    for i, s in enumerate(sensors):
        g = df[df.sensor == s].set_index("ts").reindex(site.index)
        X = g[cols].to_numpy("float32"); P[i, :, :len(cols)] = X
        P[i, :, len(cols)] = np.isnan(g.vwc.to_numpy()); P[i, :, len(cols) + 1] = np.isnan(g.logpsi.to_numpy())
        Y[i] = g[tgt].to_numpy()
    Fc = future_cov(site, level)
    return site, sensors, cols, P, Y, Fc

def samples(Y, site, ts_lo, ts_hi, step):
    t = site.index; ok_t = np.where((t >= ts_lo) & (t < ts_hi))[0]; ok_t = ok_t[(ok_t >= L) & (ok_t % step == 0)]
    S, I = np.meshgrid(np.arange(Y.shape[0]), ok_t, indexing="ij"); S, I = S.ravel(), I.ravel()
    keep = ~np.isnan(Y[S, I]); return S[keep], I[keep]

def load_hp(arch):
    """default hyper-parameters; '<arch>T' = tuned on 2021 (lstmT: dl_selected.json, tideT: dl_selected_tide.json)"""
    base = dict(hid=64 if arch.startswith("lstm") else 256, drop=0.1, lr=1e-3, wd=1e-4, bs=512)
    if arch.endswith("T"):
        f = C.ROOT / "paper_v2/runs" / ("dl_selected.json" if arch.startswith("lstm") else "dl_selected_tide.json")
        if f.exists(): base.update(__import__("json").load(open(f))["params"])
    return base

def run_fold(arch, seed, data, fold, max_ep, hp=None):
    site = data[0]; t0, t1 = C.FOLDS[fold], C.FOLDS[fold + 1]
    emb = pd.Timedelta(hours=C.EMBARGO_H + HMAX)
    tr_end = t0 - emb; va_lo = tr_end - pd.Timedelta(days=60)
    return run_split(arch, seed, data, site.index[0], va_lo - pd.Timedelta(hours=C.EMBARGO_H + HMAX), va_lo, tr_end, t0, t1, max_ep, hp or load_hp(arch), fold)

def run_split(arch, seed, data, tr_lo, tr_hi, va_lo, va_hi, te_lo, te_hi, max_ep, hp, fold=-1):
    site, sensors, cols, P, Y, Fc = data
    Str, Itr = samples(Y, site, tr_lo, tr_hi, 2)
    Sva, Iva = samples(Y, site, va_lo, va_hi, 3); Ste, Ite = samples(Y, site, te_lo, te_hi, 1)
    if len(Ste) == 0 or len(Str) < 3000: return None
    Tn = Y.shape[1]; idxY = lambda I: np.clip(I[:, None] + np.array(HZ)[None, :], 0, Tn - 1)
    def target(S, I):
        yf = Y[S[:, None], idxY(I)]; yf[(I[:, None] + np.array(HZ)[None, :]) >= Tn] = np.nan
        return yf - Y[S, I][:, None]
    Dtr = target(Str, Itr)
    # normalisation (training rows only)
    Pw = P[Str, Itr]; mu = np.nanmean(Pw, 0); sd = np.nanstd(Pw, 0); sd[~np.isfinite(sd) | (sd == 0)] = 1; mu[~np.isfinite(mu)] = 0
    Fw = Fc[Itr].reshape(-1, Fc.shape[-1]); fmu = np.nanmean(Fw, 0); fsd = np.nanstd(Fw, 0); fsd[~np.isfinite(fsd) | (fsd == 0)] = 1; fmu[~np.isfinite(fmu)] = 0
    dsd = np.nanstd(Dtr, 0); dsd[~np.isfinite(dsd) | (dsd == 0)] = 1
    Pn = torch.tensor(np.nan_to_num((P - mu) / sd), device=DEV); Fn = torch.tensor(np.nan_to_num((Fc - fmu) / fsd), device=DEV)
    win = torch.arange(-L + 1, 1, device=DEV)
    def batch(S, I):
        S_t = torch.tensor(S, device=DEV); I_t = torch.tensor(I, device=DEV)
        return Pn[S_t[:, None], I_t[:, None] + win[None, :]], Fn[I_t], S_t
    torch.manual_seed(seed); np.random.seed(seed)
    M = (LSTM2 if arch.startswith("lstm") else TiDE)(Pn.shape[-1], Fn.shape[-1], len(sensors), hid=int(hp["hid"]), drop=hp["drop"]).to(DEV)
    opt = torch.optim.AdamW(M.parameters(), lr=hp["lr"], weight_decay=hp["wd"]); dsd_t = torch.tensor(dsd, device=DEV); BS = int(hp["bs"])
    def loss_on(S, I, D, train):
        xp, xf, sid = batch(S, I); yt = torch.tensor(D, device=DEV) / dsd_t; m = torch.isfinite(yt)
        out = M(xp, xf, sid); return ((out - torch.nan_to_num(yt)) ** 2 * m).sum() / m.sum().clamp(min=1)
    Dva = target(Sva, Iva); best = (np.inf, None); bad = 0
    for ep in range(max_ep):
        M.train(); perm = np.random.permutation(len(Str))
        for k in range(0, len(perm), BS):
            b = perm[k:k + BS]; opt.zero_grad(); l = loss_on(Str[b], Itr[b], Dtr[b], True); l.backward()
            nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step()
        M.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_on(Sva[k:k + 2048], Iva[k:k + 2048], Dva[k:k + 2048], False).item() for k in range(0, len(Sva), 2048)]))
        if vl < best[0] - 1e-4: best = (vl, {k: v.detach().clone() for k, v in M.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= 5: break
    M.load_state_dict(best[1]); M.eval(); outs = []
    with torch.no_grad():
        for k in range(0, len(Ste), 4096):
            xp, xf, sid = batch(Ste[k:k + 4096], Ite[k:k + 4096]); outs.append((M(xp, xf, sid) * dsd_t).cpu().numpy())
    Dp = np.concatenate(outs); Dt = target(Ste, Ite); yn = Y[Ste, Ite]
    rows = []
    for j, h in enumerate(HZ):
        rows.append(pd.DataFrame({"ts": site.index[Ite], "sensor": np.array(sensors)[Ste], "y_now": yn, "y_future": yn + Dt[:, j],
                                  "delta": Dt[:, j], "delta_pred": Dp[:, j], "horizon": h, "fold": fold, "seed": seed, "epochs": ep + 1}))
    return pd.concat(rows)

def main():
    tgts, levels, archs, seeds = [x.split(",") for x in sys.argv[1:5]]; seeds = [int(s) for s in seeds]
    max_ep = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    for tgt in tgts:
        for lev in levels:
            data = None
            for arch in archs:
                for seed in seeds:
                    fp = OUT / f"{tgt}_{lev}_{arch}_s{seed}.parquet"
                    if fp.exists(): continue
                    if data is None: data = build(tgt, lev)
                    t = time.time(); res = [r for f in range(len(C.FOLDS) - 1) if (r := run_fold(arch, seed, data, f, max_ep)) is not None]
                    R = pd.concat(res).dropna(subset=["y_future"]); R["y_pred"] = R.y_now + R.delta_pred
                    R["target"] = tgt; R["level"] = lev; R["model"] = arch
                    R.to_parquet(str(fp) + ".tmp", index=False); os.replace(str(fp) + ".tmp", fp)
                    sk = {h: 1 - np.sqrt(((g.y_pred - g.y_future) ** 2).mean() / (g.delta ** 2).mean()) for h, g in R.groupby("horizon")}
                    print(f"{time.strftime('%H:%M:%S')} {tgt} {lev} {arch} seed{seed} ({time.time()-t:.0f}s, ep~{R.epochs.mean():.0f}) " + " ".join(f"h{h}:{v:+.3f}" for h, v in sk.items()), flush=True)

if __name__ == "__main__":
    main()
