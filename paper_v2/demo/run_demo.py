"""One-command demonstration on SYNTHETIC data (no site data needed).
  python paper_v2/demo/run_demo.py           quick (~3 min on 2 cores): data, audit gate, negative control,
                                             strict vs random-split protocol and forcing ladder F0/F2b/F3 at 72 h
  python paper_v2/demo/run_demo.py --full    all core stages at 24/72/120 h plus the paper's evaluation scripts
                                             (protocol figure, forcing-ladder figure, rain-degradation figure; ~15 min)
  add --clean to delete earlier demo runs first. Set N_JOBS for LightGBM threads.
Outputs: paper_v2/results/audit_gate.md, paper_v2/results/demo_summary.md (+ wp1_/wp2_ CSVs and figures with --full).
The numbers describe the synthetic system only; they are not the paper's results."""
import sys, os, shutil, subprocess, pathlib as pl
ROOT = pl.Path(__file__).resolve().parents[2]; S = ROOT / "paper_v2/scripts"; DM = ROOT / "paper_v2/demo"; PY = sys.executable
DEG = "F3:shift:3,F3:shift:6,F3:shift:12,F3:noise:0.3,F3:noise:0.6,F3:bias:0.7,F3:bias:1.3,F3:miss:0.2,F3:miss:0.4"
full = "--full" in sys.argv
H = "24,72,120" if full else "72"
STEPS = [("synthetic data", [DM / "make_demo_data.py"]),
         ("leakage audit gate (must PASS)", [S / "audit_gate.py"]),
         ("audit negative control (must detect the injected leak)", [DM / "audit_negative_control.py"]),
         ("evaluation protocols", [S / "run_leaky_vs_strict.py", "S,L1,L2,L3" if full else "S,L1", H]),
         ("forcing ladder", [S / "run_ladder_v2.py", "F0,F1,F2b,F2,F3" if full else "F0,F2b,F3", H])]
if full:
    STEPS += [("rain-error degradation", [S / "run_ladder_v2.py", DEG, "72", "degrade_v2"]),
              ("evaluate protocols", [S / "evaluate_wp1.py"]), ("evaluate forcing ladder", [S / "evaluate_wp2.py"])]

def summary():
    sys.path.insert(0, str(S)); import pandas as pd, metrics as M
    rows = []
    for f in sorted((ROOT / "paper_v2/runs/leaky_vs_strict").glob("*.parquet")):
        pr, tgt = f.stem.split("_")[:2]; P = pd.read_parquet(f); lo, hi = M.block_bootstrap_skill(P, B=300)
        s = M.summary(P); rows.append(("protocol " + pr, tgt, int(f.stem.split("_h")[1]), s["rmse_skill"], lo, hi, s["r2"]))
    for f in sorted((ROOT / "paper_v2/runs/ladder_v2/preds").glob("*.parquet")):
        P = pd.read_parquet(f); lo, hi = M.block_bootstrap_skill(P, B=300); s = M.summary(P)
        rows.append(("level " + P.level.iloc[0], P.target.iloc[0], int(P.horizon.iloc[0]), s["rmse_skill"], lo, hi, s["r2"]))
    T = pd.DataFrame(rows, columns=["run", "target", "horizon_h", "rmse_skill_vs_persistence", "ci_lo", "ci_hi", "r2"]).sort_values(["target", "horizon_h", "run"])
    audit = (ROOT / "paper_v2/results/audit_gate.md").read_text().split("|---|---|---|")[-1]
    md = ("# Demo summary (synthetic data)\n\nThese numbers describe the synthetic demonstration system, not Withy Beds.\n"
          "Expected pattern: the random split (L1) inflates skill relative to the strict protocol (S), and skill rises from F0 to F2b to F3.\n\n"
          "## Audit gate\n\n| check | result | detail |\n|---|---|---|" + audit + "\n## Skill (95% weekly block-bootstrap CI)\n\n" + T.round(3).to_markdown(index=False) + "\n")
    (ROOT / "paper_v2/results/demo_summary.md").write_text(md); print(md)

if __name__ == "__main__":
    os.environ.setdefault("N_JOBS", "2"); (ROOT / "paper_v2/results").mkdir(parents=True, exist_ok=True)
    data = ROOT / "paper_v2/data"
    if "--clean" in sys.argv:
        if not (data / "DEMO_DATA.md").exists() and (data / "dataset_v5.parquet").exists():
            sys.exit("--clean refused: paper_v2/data holds non-demo data")
        for d in ["leaky_vs_strict", "ladder_v2", "degrade_v2"]: shutil.rmtree(ROOT / "paper_v2/runs" / d, ignore_errors=True)
    for name, cmd in STEPS:
        print(f"\n== {name}: {' '.join(str(c) for c in cmd[1:])}", flush=True)
        r = subprocess.run([PY] + [str(c) for c in cmd], cwd=ROOT)
        if r.returncode != 0: sys.exit(f"demo step failed: {name}")
    summary()
