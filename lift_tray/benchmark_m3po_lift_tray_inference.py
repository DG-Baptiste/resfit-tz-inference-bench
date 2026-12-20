#!/usr/bin/env python3
"""ACT + M3PO lift-tray inference timing (no env.step). Run via lift_tray/run_benchmark.sh."""
from __future__ import annotations

import argparse
import os
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

import resfit.rl_finetuning.scripts.train_m3po_lift_tray as tm
from m3po.m3po import M3POAgent
from resfit.lerobot.utils.load_policy import load_policy, resolve_policy_dir
from resfit.rl_finetuning.utils.normalization import ActionScaler, StateStandardizer


def _cfg_float(cfg, expr: str) -> float:
    expr = expr.strip()
    if expr.startswith("float(") and expr.endswith(")"):
        expr = expr[6:-1].strip()
    if not expr.startswith("cfg."):
        raise ValueError(f"expected cfg.* expression, got {expr!r}")
    node = cfg
    for part in expr[4:].split("."):
        node = node[part]
    return float(node)


def _resolve_scale_expr(cfg, expr: str) -> float:
    expr = expr.strip()
    if expr.startswith("cfg."):
        return _cfg_float(cfg, expr)
    return float(expr)


def _action_scale_from_train_main(cfg) -> float:
    text = Path(tm.__file__).read_text()
    block_m = re.search(
        r"action_scaler\s*=\s*ActionScaler\.from_dataset_stats\(([\s\S]*?)\)\s*",
        text,
    )
    if not block_m:
        raise RuntimeError("Could not find ActionScaler.from_dataset_stats in train_m3po_lift_tray.py")
    block = block_m.group(1)
    kw_m = re.search(r"action_scale\s*=\s*([^,\n)]+)", block)
    if kw_m:
        return _resolve_scale_expr(cfg, kw_m.group(1))
    pos_m = re.search(
        r'dataset\.meta\.stats\["action"\],\s*([^,\n]+)',
        block,
    )
    if pos_m:
        return _resolve_scale_expr(cfg, pos_m.group(1))
    raise RuntimeError(f"Could not parse action_scale from: {block[:200]!r}")


def _env_name_for_cfg(cfg) -> str:
    if hasattr(cfg, "env_name") and cfg.env_name:
        return str(cfg.env_name)
    if str(getattr(cfg, "reward_mode", "")) == "load_coherent":
        return "TwoArmLiftTrayM3PO"
    return "TwoArmLiftTrayM3POBaseline"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-policy-dir", default=os.environ.get("BASE_POLICY_DIR"))
    parser.add_argument("--m3po-ckpt", default=os.environ.get("RESFIT_M3PO_CKPT"))
    parser.add_argument("--repeats", type=int, default=3000)
    parser.add_argument("--warmup", type=int, default=200)
    args = parser.parse_args()
    if not args.m3po_ckpt:
        raise SystemExit("Set --m3po-ckpt or RESFIT_M3PO_CKPT")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_dir = Path(tm.__file__).resolve().parent.parent / "config"

    GlobalHydra.instance().clear()
    overrides = [
        "reward_mode=load_coherent",
        "debug=true",
        "wandb.mode=disabled",
        f"resume_checkpoint={args.m3po_ckpt}",
    ]
    if args.base_policy_dir:
        overrides.insert(0, f"base_policy.local_path={args.base_policy_dir}")

    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="m3po_lift_tray_config", overrides=overrides)

    if cfg.seed is None:
        cfg.seed = random.randint(0, 2**31 - 1)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    policy_dir, _ = resolve_policy_dir(
        local_path=cfg.base_policy.local_path,
        wandb_id=cfg.base_policy.wandb_id,
        step=cfg.base_policy.wt_type,
        artifact_version=cfg.base_policy.wt_version,
    )
    base_policy = load_policy(policy_dir).to(device).eval()
    dataset = LeRobotDataset(cfg.offline_data.name, video_backend="pyav")

    action_scale = _action_scale_from_train_main(cfg)
    action_scaler = ActionScaler.from_dataset_stats(
        dataset.meta.stats["action"],
        action_scale,
        cfg.offline_data.min_action_range,
        device,
    )
    state_standardizer = StateStandardizer.from_dataset_stats(
        dataset.meta.stats["observation.state"],
        cfg.offline_data.min_state_std,
        device,
    )
    env_name = _env_name_for_cfg(cfg)
    env = tm._make_env(
        cfg=cfg,
        env_name=env_name,
        policy=base_policy,
        scaler=action_scaler,
        standardizer=state_standardizer,
        device=str(device),
        debug=bool(cfg.debug),
    )
    env.reset()

    agent = M3POAgent.load(args.m3po_ckpt, device=device)
    agent.eval()

    def infer():
        raw = env.vec_env._convert_obs_to_torch(env.vec_env._last_obs, str(device))
        with torch.no_grad():
            act_in = (
                env._obs_for_base_policy(raw)
                if hasattr(env, "_obs_for_base_policy")
                else raw
            )
            base_naction = action_scaler.scale(base_policy.select_action(act_in))
            if hasattr(env, "_apply_hand_targets"):
                base_naction, _ = env._apply_hand_targets(base_naction)
            aug = env._augment_obs(raw, base_naction)
            flat_np = tm._flat_observation(aug).detach().cpu().numpy()
            if flat_np.ndim == 1:
                flat_np = flat_np[None, :]
            residual, _, _ = agent.act_np(flat_np, deterministic=True, first_step=False)
            res_t = torch.as_tensor(residual, device=device, dtype=base_naction.dtype)
            if res_t.ndim == 1:
                res_t = res_t.unsqueeze(0)
            if hasattr(env, "_gate_residual"):
                eff, _ = env._gate_residual(res_t)
            else:
                eff = res_t
            return torch.clamp(base_naction + eff, -1.0, 1.0)

    for _ in range(args.warmup):
        infer()
    if device.type == "cuda":
        torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        infer()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()

    print("task", _env_name_for_cfg(cfg))
    print("median_ms", statistics.median(times))
    print("p95_ms", times[int(0.95 * (len(times) - 1))])
    print("max_ms", max(times))
    print("limit_ms", 5.0)
    env.close()


if __name__ == "__main__":
    main()