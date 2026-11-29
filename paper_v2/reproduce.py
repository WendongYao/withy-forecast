"""One-command reproduction of every table and figure in paper_v2 (resumable; finished cells are skipped).
usage:  python paper_v2/reproduce.py [stage ...]      (no stage = all, in order)
stages: data tune audit ladder degrade wp3 baselines gefs gefs_ens dl prob warn robust shap extras gefs_long evaluate
Data: dataset_v5 (UTC, end-labelled rain; real-time-causal past rain rain_rt) is the model input; see build_dataset_v5.py.
Parallelism: set N_JOBS (LightGBM threads per process). GEFS download (stage 'gefs') needs ecCodes (Linux/WSL)."""
import os, sys, subprocess, pathlib as pl
ROOT = pl.Path(__file__).resolve().parents[1]; S = ROOT / "paper_v2/scripts"; PY = sys.executable
H = "1,6,12,24,48,72,120"; DEG = "F3:shift:3,F3:shift:6,F3:shift:12,F3:noise:0.3,F3:noise:0.6,F3:bias:0.7,F3:bias:1.3,F3:miss:0.2,F3:miss:0.4"
STAGES = {
 "data":      [["build_dataset_v2.py"], ["build_dataset_v3.py"], ["build_dataset_v5.py"], ["fig_data_overview.py"]],
 "tune":      [["tune_optuna_2021.py", "100000"]],
 "audit":     [["audit_gate.py"]],
 "ladder":    [["run_leaky_vs_strict.py"], ["run_ladder_v2.py", "F0,F1,F2,F3", H]],
 "degrade":   [["run_ladder_v2.py", DEG, "24,72,120", "degrade_v2"]],
 "wp3":       [["run_wp3.py", "vwc,logpsi", "F0,F2,F3", "base,mono,shrink,hurdle,censor,mono+hurdle,mono+censor,mono+shrink", H]],
 "baselines": [["run_baselines.py", "vwc,logpsi", "F0,F2,F3", "damped,clim,ridge,bucket", H]],
 "gefs":      [["gefs_fetch.py", "2020-12-05", "2023-08-31", "1e9", "32"], ["gefs_features.py"],
               ["run_ladder_v2.py", "F2b", H], ["run_wp3.py", "vwc,logpsi", "F2b", "base,shrink,hurdle", H],
               ["run_baselines.py", "vwc,logpsi", "F2b", "ridge,bucket", H]],
 "gefs_ens":  [["gefs_fetch_members.py", "2020-12-05", "2023-08-31", "1e9", "32"], ["gefs_members_features.py"],
               ["run_ladder_v2.py", "F2e", H, "ladder_ens"], ["run_prob.py", "vwc,logpsi", "F2e", H],
               ["run_warn_clf.py", "psi10,psi20,psi50,vwc02", "F2e", H]],
 "dl":        [["tune_dl_2021.py", "20"], ["run_dl.py", "vwc,logpsi", "F0,F2,F3,F2b", "lstm,tide,lstmT", "0,1,2", "40"]],
 "prob":      [["run_prob.py", "vwc,logpsi", "F0,F2,F3,F2b", H]],
 "warn":      [["run_warn_clf.py", "psi10,psi20,psi50,vwc02", "F0,F2b,F2,F3", H]],
 "robust":    [["run_robust.py", "vwc,logpsi", "F0,F2,F3", "emb240,altcfg,loso", "24,72,120"]],
 "shap":      [["run_shap.py"], ["run_shap_fine.py"]],
 "extras":    [["tune_dl_2021.py", "20", "tide"], ["run_dl.py", "vwc,logpsi", "F0,F2,F3,F2b", "tideT", "0,1,2", "40"],
               ["run_learning_curve.py"], ["run_lgbm_seeds.py"]],
 "gefs_long": [["gefs_fetch_long.py", "2020-12-05", "2023-08-31"], ["gefs_features_long.py"],
               ["run_ladder_long.py", "F0,F1,F2b,F2,F3", "168,240,336"]],
 "evaluate":  [["evaluate_wp1.py"], ["evaluate_wp2.py"], ["evaluate_wp3.py"], ["evaluate_models.py", "shrink"],
               ["evaluate_prob.py"], ["evaluate_events.py"], ["evaluate_warnings.py"], ["evaluate_warn_clf.py"],
               ["evaluate_robust.py"], ["old_vs_new.py"], ["evaluate_stratified.py"], ["evaluate_ens.py"], ["evaluate_extras.py"]],
}
for st in (sys.argv[1:] or list(STAGES)):
    for cmd in STAGES[st]:
        print(f"== [{st}] {' '.join(cmd)}", flush=True)
        r = subprocess.run([PY, str(S / cmd[0])] + cmd[1:], cwd=ROOT)
        if r.returncode != 0: sys.exit(f"stage {st} failed: {cmd}")
