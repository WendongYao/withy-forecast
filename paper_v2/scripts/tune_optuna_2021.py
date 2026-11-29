"""Optuna inner tuning on 2021 only (resumable; sqlite storage). Never touches 2022+ (all test folds)."""
import sys, json, time, pathlib as pl, numpy as np, pandas as pd, optuna, lightgbm as lgb
sys.path.insert(0, str(pl.Path(__file__).parent)); import ladder_core as C
OUT = C.ROOT / "paper_v2/runs/tune_v3"; OUT.mkdir(parents=True, exist_ok=True)
T0, T1 = pd.Timestamp("2021-07-01"), pd.Timestamp("2022-01-01")
CASES = [(t, h, l) for t in ["vwc", "logpsi"] for h in [24, 72] for l in ["F0", "F3"]]

def build_cache():
    for tgt in ["vwc", "logpsi"]:
        df = C.load(tgt); site = df.groupby("ts").first().sort_index(); X = C.state_features(df)
        base = [c for c in X.columns if c not in ("ts", "sensor")]
        for h in [24, 72]:
            D = C.labelled(df, X, tgt, h)
            for lev in ["F0", "F3"]:
                fp = OUT / f"cache_{tgt}_{lev}_h{h}.parquet"
                if fp.exists(): continue
                DL, cols = C.design(D, site, h, lev, base)
                tr = DL[(DL.ts + pd.Timedelta(hours=h) < T0 - pd.Timedelta(hours=C.EMBARGO_H)) & (DL.ts.dt.hour % 2 == 0)]
                va = DL[(DL.ts >= T0) & (DL.ts < T1)]
                pd.concat([tr.assign(_set="tr"), va.assign(_set="va")])[cols + ["delta", "_set"]].to_parquet(fp)
                json.dump(cols, open(OUT / f"cols_{tgt}_{lev}_h{h}.json", "w"))

def objective(trial, data):
    p = dict(C.BASE_PARAMS)
    p.update(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
             n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
             num_leaves=trial.suggest_int("num_leaves", 7, 63, log=True),
             min_child_samples=trial.suggest_int("min_child_samples", 50, 2000, log=True),
             reg_lambda=trial.suggest_float("reg_lambda", 0.1, 50, log=True),
             colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
             subsample=trial.suggest_float("subsample", 0.5, 1.0))
    sk = []
    for key, (tr, va, cols) in data.items():
        m = lgb.LGBMRegressor(**p).fit(tr[cols], tr["delta"], categorical_feature=["sensor_id"])
        e = m.predict(va[cols]) - va["delta"]
        s = 1 - np.sqrt((e ** 2).mean()) / np.sqrt((va["delta"] ** 2).mean())
        trial.set_user_attr(key, float(s)); sk.append(s)
    return float(np.mean(sk))

if __name__ == "__main__":
    build_cache()
    if len(sys.argv) > 1 and sys.argv[1] == "--cache-only": sys.exit()
    data = {}
    for t, h, l in CASES:
        Z = pd.read_parquet(OUT / f"cache_{t}_{l}_h{h}.parquet"); cols = json.load(open(OUT / f"cols_{t}_{l}_h{h}.json"))
        data[f"{t}_{l}_h{h}"] = (Z[Z._set == "tr"], Z[Z._set == "va"], cols)
    st = optuna.create_study(study_name="lgbm2021", direction="maximize", storage="sqlite:///" + str(pl.Path.home() / "optuna_lgbm2021.db"),
                             load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42))
    if len(st.trials) == 0:  # seed with the previously hand-picked config
        st.enqueue_trial(dict(learning_rate=0.03, n_estimators=300, num_leaves=15, min_child_samples=400, reg_lambda=5.0, colsample_bytree=0.8, subsample=0.8))
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 150
    t0 = time.time()
    while time.time() - t0 < budget and len([t for t in st.trials if t.state.name == "COMPLETE"]) < 40:
        st.optimize(lambda tr: objective(tr, data), n_trials=1)
    done = [t for t in st.trials if t.state.name == "COMPLETE"]
    print("completed trials:", len(done), "best:", round(st.best_value, 4), st.best_params)
    if len(done) >= 40:
        json.dump({"params": st.best_params, "value": st.best_value, "per_case": st.best_trial.user_attrs,
                   "n_trials": len(done)}, open(C.ROOT / "paper_v2/runs/optuna_selected.json", "w"), indent=1)
        print("saved optuna_selected.json")
