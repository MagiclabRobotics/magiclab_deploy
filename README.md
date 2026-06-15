# deploy_mimic

Real-robot deployment for `magicbot-z1-mimic` (BeyondMimic) on Z1.

English | [中文](README_zh.md)

## Overview

This project runs the exported `policy.onnx` on a real Z1 robot with the same 124-D observation layout as `scripts/sim2sim_mujoco.py`.

Control flow:

`zero torque -> default pose -> active mimic`

## Quick Start

```bash
cd /home/sean/ws_small/deploy_mimic
./run_nx.sh
```

## Dependencies

- Python 3.10
- MagicBot Z1 SDK (`magicbot_z1_python`)
- Optional gamepad for start/stop and estop

## Environment Setup

Create the Conda environment with `deploy_mimic.yaml`:

```bash
conda env create -f deploy_mimic.yaml
conda activate deploy_mimic
```

If PyTorch is not already installed in the environment, install it separately. The exact command depends on your platform and CUDA version.

A common example:

```bash
pip install torch torchvision torchaudio
```

## SDK Environment Variables

Before starting the controller, make sure the SDK dynamic library paths are set correctly.

For x86_64:

```bash
export PYTHONPATH=/path/to/magicbot-z1_sdk-1.2.x/lib/x86_64${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/path/to/magicbot-z1_sdk-1.2.x/lib/x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

For Jetson / aarch64:

```bash
export PYTHONPATH=/path/to/magicbot-z1_sdk-1.2.x/lib/aarch64${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/path/to/magicbot-z1_sdk-1.2.x/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

If your system also needs `libstdc++`, you may need:

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
```

## Run

Main entry:

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

Recommended shell wrapper on NX:

```bash
./run_nx.sh
```

`run_nx.sh` currently assumes:

- Conda is installed at `$HOME/miniconda3`
- The environment name is `deploy_mimic`
- The SDK is located at `$HOME/ws_small/magicbot-z1_sdk-1.2.x/lib/aarch64`

If your local paths differ, update the script first.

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

## Joint Index Order

`kps` and `kds` follow the policy joint order. When tuning PD gains, first locate the policy index, then map it to the SDK joint group and group-local index.

| Policy Index | Policy Joint Name | SDK Group / Local Index |
| --- | --- | --- |
| 0 | `left_hip_pitch_joint` | `leg / 0` |
| 1 | `right_hip_pitch_joint` | `leg / 6` |
| 2 | `waist_yaw_joint` | `waist / 0` |
| 3 | `left_hip_roll_joint` | `leg / 1` |
| 4 | `right_hip_roll_joint` | `leg / 7` |
| 5 | `left_shoulder_pitch_joint` | `arm / 0` |
| 6 | `right_shoulder_pitch_joint` | `arm / 5` |
| 7 | `left_hip_yaw_joint` | `leg / 2` |
| 8 | `right_hip_yaw_joint` | `leg / 8` |
| 9 | `left_shoulder_roll_joint` | `arm / 1` |
| 10 | `right_shoulder_roll_joint` | `arm / 6` |
| 11 | `left_knee_joint` | `leg / 3` |
| 12 | `right_knee_joint` | `leg / 9` |
| 13 | `left_shoulder_yaw_joint` | `arm / 2` |
| 14 | `right_shoulder_yaw_joint` | `arm / 7` |
| 15 | `left_ankle_pitch_joint` | `leg / 4` |
| 16 | `right_ankle_pitch_joint` | `leg / 10` |
| 17 | `left_elbow_joint` | `arm / 3` |
| 18 | `right_elbow_joint` | `arm / 8` |
| 19 | `left_ankle_roll_joint` | `leg / 5` |
| 20 | `right_ankle_roll_joint` | `leg / 11` |
| 21 | `left_wrist_yaw_joint` | `arm / 4` |
| 22 | `right_wrist_yaw_joint` | `arm / 9` |

## Timing

In the current default configuration:

- `simulation_dt: 0.002`
- `control_decimation: 10`

This means:

- The low-level control command period is 0.002 seconds
- Policy and odometry inference run once every 10 control cycles, or 50 Hz

## Safety

- The program switches the robot into low-level control mode.
- Keyboard `Space` or gamepad `LB + RB` triggers an estop.
- On exit, the program first enters damping / zero-torque handling before disconnecting.
- Before deploying on a real robot, verify that the gains, default pose, and speed limits are reasonable.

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

## Input Control

If stdin is an interactive TTY, the code prefers SSH keyboard control; otherwise it falls back to gamepad input.

### SSH Keyboard Control

When running in a foreground SSH terminal, the following keys are available:

- `W/S`: forward / backward
- `A/D`: left / right
- `Q/E`: turn left / turn right
- `Z`: zero the current velocity command
- `J`: trigger startup, moving from zero torque into the default pose
- `K`: enter active control
- `X`: stop the active control loop
- `Space`: estop

If the terminal state becomes corrupted after an abnormal exit, run:

```bash
stty sane
```

### Gamepad Control

Gamepad input logic lives in `gamepad_reader_btp.py`.

Behavior:

- Left stick: planar velocity
- Right axis: yaw rate
- `LB + RB`: estop
- `A/B/X/Y` buttons are forwarded to the controller state machine

You can test gamepad reading separately:

```bash
python gamepad_reader_btp.py
```

## Troubleshooting

- `FileNotFoundError`: check `policy/policy.onnx` and `motion/simple_dance.npz`
- Robot connect failed: verify `local_ip` and the NX-side control stack
- No gamepad: keyboard fallback is enabled in `deploy_mimic_z1.py`
