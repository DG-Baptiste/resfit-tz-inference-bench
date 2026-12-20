#!/usr/bin/env python3
"""Median inference time for bimanual-tube PPO actor (obs in, action out). No MuJoCo."""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch
from stable_baselines3 import PPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="pretrained/xy2_release_candidate/ppo.zip",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3000)
    parser.add_argument("--warmup", type=int, default=200)
    args = parser.parse_args()

    device = args.device
    model = PPO.load(args.checkpoint, device=device)
    obs = np.zeros(model.observation_space.shape, dtype=np.float32)

    def infer():
        with torch.inference_mode():
            model.predict(obs, deterministic=True)

    for _ in range(args.warmup):
        infer()
    if device == "cuda":
        torch.cuda.synchronize()

    times: list[float] = []
    for _ in range(args.repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        infer()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    p95 = times[int(0.95 * (len(times) - 1))]
    print("checkpoint", args.checkpoint)
    print("device", device, "observation_dim", obs.shape[0], "repeats", args.repeats)
    print("median_ms", statistics.median(times))
    print("p95_ms", p95)
    print("max_ms", max(times))
    print("limit_ms", 5.0)


if __name__ == "__main__":
    main()