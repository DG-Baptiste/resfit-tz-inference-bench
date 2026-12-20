#!/usr/bin/env bash
set -euo pipefail

TUBE_REPO="${TUBE_REPO:-$HOME/dev/RL/Darweshi/bimanual-tube-paper}"
BENCH_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="$BENCH_ROOT/tube/benchmark_actor_inference.py"

CKPT="${TUBE_PPO_CKPT:-$TUBE_REPO/pretrained/xy2_release_candidate/ppo.zip}"
if [[ ! -f "$CKPT" ]]; then
  echo "Checkpoint not found: $CKPT" >&2
  echo "Set TUBE_PPO_CKPT or TUBE_REPO (repo with pretrained/xy2_release_candidate/ppo.zip)" >&2
  exit 1
fi

# Use tube venv if present; else current env (must have stable_baselines3 + torch)
if [[ -f "$TUBE_REPO/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$TUBE_REPO/.venv/bin/activate"
fi

echo "TUBE_REPO=$TUBE_REPO"
echo "checkpoint=$CKPT"
exec python "$SCRIPT" --checkpoint "$CKPT" --device cuda --repeats "${REPEATS:-3000}" "$@"