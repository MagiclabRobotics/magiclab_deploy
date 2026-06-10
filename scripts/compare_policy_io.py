#!/usr/bin/env python3
"""Compare sim2sim and deploy policy obs/action logs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


HEADER_RE = re.compile(r"^=+ policy step\s+(\d+)\s+motion_t=(\d+)\s+=+$")
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

OBS_SEGMENTS = (
    ("command", 0, 46),
    ("anchor_ori_6d", 46, 52),
    ("base_ang_vel", 52, 55),
    ("joint_pos_rel", 55, 78),
    ("joint_vel", 78, 101),
    ("last_action", 101, 124),
)


def parse_array(lines: list[str], start: int) -> tuple[np.ndarray, int]:
    i = start
    while i < len(lines) and not lines[i].lstrip().startswith("["):
        i += 1
    if i >= len(lines):
        raise ValueError("array start not found")

    chunks: list[str] = []
    depth = 0
    while i < len(lines):
        line = lines[i]
        chunks.append(line)
        depth += line.count("[") - line.count("]")
        i += 1
        if chunks and depth <= 0 and "]" in line:
            break

    text = " ".join(chunks)
    return np.array([float(x) for x in FLOAT_RE.findall(text)], dtype=np.float64), i


def parse_policy_log(path: Path) -> dict[int, tuple[int, np.ndarray, np.ndarray]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
    i = 0
    while i < len(lines):
        match = HEADER_RE.match(lines[i].strip())
        if match is None:
            i += 1
            continue

        step = int(match.group(1))
        motion_t = int(match.group(2))
        obs, i = parse_array(lines, i + 1)
        action, i = parse_array(lines, i)
        blocks[step] = (motion_t, obs, action)
    return blocks


def max_abs(values: np.ndarray) -> tuple[float, int]:
    if values.size == 0:
        return 0.0, -1
    idx = int(np.argmax(np.abs(values)))
    return float(abs(values[idx])), idx


def top_diffs(diff: np.ndarray, count: int = 5) -> str:
    if diff.size == 0:
        return ""
    top = np.argsort(np.abs(diff))[-count:][::-1]
    return ", ".join(f"{int(i)}:{diff[i]:+.6g}" for i in top)


def compare_step(
    step: int,
    sim: tuple[int, np.ndarray, np.ndarray],
    deploy: tuple[int, np.ndarray, np.ndarray],
    *,
    top: int,
) -> None:
    sim_t, sim_obs, sim_action = sim
    dep_t, dep_obs, dep_action = deploy

    print(f"========== compare policy step {step} ==========")
    print(f"motion_t: sim2sim={sim_t} deploy={dep_t}")

    if sim_obs.shape != dep_obs.shape:
        print(f"obs shape mismatch: sim2sim={sim_obs.shape} deploy={dep_obs.shape}")
    else:
        obs_diff = dep_obs - sim_obs
        val, idx = max_abs(obs_diff)
        print(f"obs max_abs={val:.6g} idx={idx} deploy-sim={obs_diff[idx]:+.6g}")
        for name, lo, hi in OBS_SEGMENTS:
            seg = obs_diff[lo:hi]
            seg_val, seg_idx = max_abs(seg)
            print(f"  {name:14s} max_abs={seg_val:.6g} idx={lo + seg_idx}")
        print(f"  obs top{top}: {top_diffs(obs_diff, top)}")

    if sim_action.shape != dep_action.shape:
        print(f"action shape mismatch: sim2sim={sim_action.shape} deploy={dep_action.shape}")
    else:
        action_diff = dep_action - sim_action
        val, idx = max_abs(action_diff)
        print(f"action max_abs={val:.6g} idx={idx} deploy-sim={action_diff[idx]:+.6g}")
        print(f"  action top{top}: {top_diffs(action_diff, top)}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sim-log",
        default="/home/sean/ws_small/magicbot-mimic/log_yu.txt",
        type=Path,
        help="sim2sim policy IO log",
    )
    parser.add_argument(
        "--deploy-log",
        default=Path(__file__).resolve().parents[1] / "log.txt",
        type=Path,
        help="deploy_mimic log.txt with policy IO blocks",
    )
    parser.add_argument("--steps", default=10, type=int, help="number of policy steps to compare")
    parser.add_argument("--top", default=5, type=int, help="number of largest diffs to print")
    args = parser.parse_args()

    sim_blocks = parse_policy_log(args.sim_log)
    deploy_blocks = parse_policy_log(args.deploy_log)
    if not sim_blocks:
        raise SystemExit(f"no policy IO blocks found in sim log: {args.sim_log}")
    if not deploy_blocks:
        raise SystemExit(f"no policy IO blocks found in deploy log: {args.deploy_log}")

    for step in range(args.steps):
        if step not in sim_blocks:
            print(f"step {step}: missing in sim log")
            continue
        if step not in deploy_blocks:
            print(f"step {step}: missing in deploy log")
            continue
        compare_step(step, sim_blocks[step], deploy_blocks[step], top=args.top)


if __name__ == "__main__":
    main()
