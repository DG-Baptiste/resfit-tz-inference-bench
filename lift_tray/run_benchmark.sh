#!/usr/bin/env bash
set -euo pipefail

LIFTTRAY_REPO="${LIFTTRAY_REPO:-$HOME/dev/RL/Darweshi/residual-offpolicy-rl-lifttray-m3po-v2}"
BENCH_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="$BENCH_ROOT/lift_tray/benchmark_m3po_lift_tray_inference.py"

if [[ ! -d "$LIFTTRAY_REPO/resfit" ]]; then
  echo "LIFTTRAY_REPO must point at residual-offpolicy-rl-lifttray-m3po-v2 (has resfit/). Got: $LIFTTRAY_REPO" >&2
  exit 1
fi

cd "$LIFTTRAY_REPO"
export PYTHONPATH="$LIFTTRAY_REPO:$LIFTTRAY_REPO/third_party/M3PO${PYTHONPATH:+:$PYTHONPATH}"
export CACHE_DIR="${CACHE_DIR:-$HOME/resfit_runs}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export M3PO_DISABLE_TRITON="${M3PO_DISABLE_TRITON:-1}"

export BASE_POLICY_DIR="${BASE_POLICY_DIR:-$HOME/resfit_runs/bc_run_2026-10-30_16-46-21_dexmg-two-arm-lift-tray_act/best_step_80000/policy}"
export RESFIT_M3PO_CKPT="${RESFIT_M3PO_CKPT:-$HOME/resfit_runs/run_2026-11-04_11-51-46_lifttray-m3po-v2-load-coherent/models/latest.pt}"

echo "LIFTTRAY_REPO=$LIFTTRAY_REPO"
echo "BASE_POLICY_DIR=$BASE_POLICY_DIR"
echo "RESFIT_M3PO_CKPT=$RESFIT_M3PO_CKPT"

exec python "$SCRIPT" \
  --base-policy-dir "$BASE_POLICY_DIR" \
  --m3po-ckpt "$RESFIT_M3PO_CKPT" \
  "$@"