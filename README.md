# deploy_mimic

Real-robot deployment for `magicbot-z1-mimic` (BeyondMimic) on Z1.

English | [中文](README_zh.md)

## Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Dependencies](#dependencies)
- [Run](#run)
- [Config](#config)
- [Project Layout](#project-layout)
- [Troubleshooting](#troubleshooting)

## Overview

This project runs the exported `policy.onnx` on a real Z1 robot with the same 124-D observation layout as `scripts/sim2sim_mujoco.py`.

Control flow:

`zero torque -> default pose -> active mimic`

## Quick Start

```bash
cd /home/eame/ws_small/deploy_mimic
./run_nx.sh
```

## Dependencies

- Python 3.10
- MagicBot Z1 SDK (`magicbot_z1_python`)
- Optional gamepad for start/stop and estop

## Run

Main entry:

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

Recommended shell wrapper on NX:

```bash
./run_nx.sh
```

## Config

Main config: `configs/z1_mimic_23dof.yaml`

Key parameter groups are summarized below:

| Group | Fields | What they control |
| --- | --- | --- |
| Asset paths | `policy_path`, `motion_path` | File paths for the ONNX policy and the reference motion file. The program fails at startup if either file is missing. |
| Network | `local_ip` | NX-side local IP passed into the SDK during robot initialization. This must match the active interface used to talk to the robot. |
| Timing | `simulation_dt`, `control_decimation` | `simulation_dt` is the low-level control period. `control_decimation` controls how many low-level cycles run between two policy inference steps. |
| Motion anchor | `motion_anchor_idx` | Body index used as the orientation anchor inside the reference motion file. Wrong values usually cause bad orientation observations and poor tracking. |
| Active-policy gains | `kps`, `kds` | Joint-space PD gains used during active mimic tracking, in policy joint order. These should stay aligned with the exported policy metadata and real-robot tuning. |
| Recovery/default-pose gains | `rec_leg_kp`, `rec_leg_kd`, `arm_kp`, `arm_kd`, `waist_kp`, `waist_kd`, `head_kp`, `head_kd` | Gains used when moving into and holding the default pose. Legs use the recovery gains; arms, waist, and head use the configured SDK-group gains. |
| Default pose | `default_leg_angles`, `default_leg_pose_offset`, `default_arm_angles`, `default_waist_angles`, `default_head_angles` | Reference joint targets used for startup interpolation and default-pose holding. `default_leg_pose_offset` is added on top of `default_leg_angles` in SDK order. |
| Joint modes | `leg_mode`, `arm_mode`, `waist_mode`, `head_mode` | SDK operation modes sent to each joint group when publishing commands. |
| Extra damping | `extra_kds` | Additional damping term forwarded to the leg joints in active control. Keeping these at zero avoids the SDK ankle torque-mode branch. |
| Default-pose transition | `interp_duration`, `recovery_gain_ramp`, `recovery_gain_ramp_start`, `recovery_gain_ramp_end`, `recovery_kp_scale` | Control how the robot moves from its current pose into the default pose and how fast gains ramp up during that transition. |
| Safety limits | `action_clip`, `hip_roll_action_clip`, `torque_clip` | Optional clipping on raw policy actions and PD torque. Use these to limit aggressive commands during bring-up. |

The config filename passed to `--config` is resolved relative to `configs/`. Example:

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

## Project Layout

```text
deploy_mimic/
├── deploy_mimic_z1.py
├── config_mimic.py
├── configs/z1_mimic_23dof.yaml
├── run_nx.sh
├── utils/
│   ├── math_utils.py
│   ├── motion.py
│   └── joint_mapping.py
├── gamepad_reader_btp.py
├── policy/policy.onnx
└── motion/simple_dance.npz
```

## Troubleshooting

- `FileNotFoundError`: check `policy/policy.onnx` and `motion/simple_dance.npz`
- Robot connect failed: verify `local_ip` and the NX-side control stack
- No gamepad: keyboard fallback is enabled in `deploy_mimic_z1.py`
