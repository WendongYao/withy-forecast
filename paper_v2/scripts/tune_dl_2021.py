"""Optuna tuning of the seq2seq LSTM on 2021 only (mirrors tune_optuna_2021.py for LightGBM).
train issue times < 2021-09-01 (incl. the 2021 summer drydown); early-stopping block 2021-09-11..2021-10-15;
scored on 2021-10-25..2021-12-31 (autumn rewetting). All inside 2021; >= 10-day gaps between blocks.
Objective: mean RMSE skill vs persistence at 24/72/120 h over {vwc, logpsi} x {F0, F3}. Resumable (sqlite in home dir)."""
import sys, json, time, pathlib as pl, numpy as np, pandas as pd, optuna
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C, run_dl as D
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
ARCH = sys.argv[2] if len(sys.argv) > 2 else "lstm"          # lstm | tide
TAG = "" if ARCH == "lstm" else "_" + ARCH
T = dict(tr_lo=pd.Timestamp("2020-12-01"), tr_hi=pd.Timestamp("2021-09-01"), va_lo=pd.Timestamp("2021-09-11"),
         va_hi=pd.Timestamp("2021-10-15"), te_lo=pd.Timestamp("2021-10-25"), te_hi=pd.Timestamp("2022-01-01"))
DATA = {(t, l): D.build(t, l) for t in ["vwc", "logpsi"] for l in ["F0", "F3"]}
def objective(trial):
    hp = dict(hid=trial.suggest_categorical("hid", [32, 64, 128] if ARCH == "lstm" else [128, 256, 512]), drop=trial.suggest_float("drop", 0.0, 0.3),
              lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True), wd=trial.suggest_float("wd", 1e-6, 1e-3, log=True),
              bs=trial.suggest_categorical("bs", [256, 512, 1024]))
    sk = []
    for key, data in DATA.items():
        R = D.run_split(ARCH, 0, data, T["tr_lo"], T["tr_hi"], T["va_lo"], T["va_hi"], T["te_lo"], T["te_hi"], 40, hp)
        R = R.dropna(subset=["y_future"])
        for h in [24, 72, 120]:
            g = R[R.horizon == h]; s = 1 - np.sqrt(((g.y_now + g.delta_pred - g.y_future) ** 2).mean() / (g.delta ** 2).mean())
            trial.set_user_attr(f"{key[0]}_{key[1]}_h{h}", float(s)); sk.append(s)
    return float(np.mean(sk))
st = optuna.create_study(study_name=f"{ARCH}2021b", direction="maximize", load_if_exists=True,
                         storage="sqlite:///" + str(pl.Path.home() / f"optuna_{ARCH}2021b.db"), sampler=optuna.samplers.TPESampler(seed=42))
if len(st.trials) == 0: st.enqueue_trial(dict(hid=64 if ARCH == "lstm" else 256, drop=0.1, lr=1e-3, wd=1e-4, bs=512))   # current defaults as trial 0
while len([t for t in st.trials if t.state.name == "COMPLETE"]) < N_TRIALS:
    t0 = time.time(); st.optimize(objective, n_trials=1)
    print(f"{time.strftime('%H:%M:%S')} trial {len(st.trials)-1}: {st.trials[-1].value} {st.trials[-1].params} ({time.time()-t0:.0f}s) best={st.best_value:.4f}", flush=True)
json.dump({"params": st.best_params, "value": st.best_value, "default_value": st.trials[0].value, "per_case": st.best_trial.user_attrs,
           "n_trials": N_TRIALS}, open(C.ROOT / f"paper_v2/runs/dl_selected{TAG}.json", "w"), indent=1)
print("saved dl_selected.json", st.best_params, st.best_value, "default:", st.trials[0].value)
