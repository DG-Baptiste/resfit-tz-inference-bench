# ResFit TZ 3.2.12.2 inference benchmarks

Scripts to measure **policy-only** latency (observation → action, no MuJoCo `step`).

## Lift tray (ACT + M3PO v2)

Requires an existing checkout of `residual-offpolicy-rl-lifttray-m3po-v2` on the machine (e.g. Dmitry's `~/dev/RL/Darweshi/...`) with `residual` conda env, checkpoints, and `third_party/M3PO`.

```bash
conda activate residual
git clone https://github.com/DG-Baptiste/resfit-tz-inference-bench.git
export LIFTTRAY_REPO="$HOME/dev/RL/Darweshi/residual-offpolicy-rl-lifttray-m3po-v2"
export BASE_POLICY_DIR="$HOME/resfit_runs/bc_run_2026-10-30_16-46-21_dexmg-two-arm-lift-tray_act/best_step_80000/policy"
export RESFIT_M3PO_CKPT="$HOME/resfit_runs/run_2026-11-04_11-51-46_lifttray-m3po-v2-load-coherent/models/latest.pt"

bash resfit-tz-inference-bench/lift_tray/run_benchmark.sh
```

Prints `median_ms`, `p95_ms`, `max_ms` (TZ limit reference: 5 ms).