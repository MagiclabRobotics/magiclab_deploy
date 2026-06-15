# deploy_mimic

Z1 真机部署工程，用于运行 `magicbot-z1-mimic`（BeyondMimic）导出的 `policy.onnx`。

[English](README.md) | 中文

## 概览

本项目在真机 Z1 上运行策略，观测布局与 `scripts/sim2sim_mujoco.py` 保持一致，长度为 124 维。

控制流程：

`零力矩 -> 默认站姿 -> mimic 跟踪`

## 快速开始

```bash
cd /home/sean/ws_small/deploy_mimic
./run_nx.sh
```

## 依赖

- Python 3.10
- MagicBot Z1 SDK (`magicbot_z1_python`)
- 可选手柄，用于启动、停止和急停

## 环境安装

使用 `deploy_mimic.yaml` 创建 Conda 环境：

```bash
conda env create -f deploy_mimic.yaml
conda activate deploy_mimic
```

如果环境中还没有 PyTorch，需要单独安装。具体安装方式取决于你的平台和 CUDA 版本。

一个常见示例：

```bash
pip install torch torchvision torchaudio
```

## SDK 环境变量

启动控制器前，需要正确设置 SDK 动态库路径。

对于 x86_64：

```bash
export PYTHONPATH=/path/to/magicbot-z1_sdk-1.2.x/lib/x86_64${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/path/to/magicbot-z1_sdk-1.2.x/lib/x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

对于 Jetson / aarch64：

```bash
export PYTHONPATH=/path/to/magicbot-z1_sdk-1.2.x/lib/aarch64${PYTHONPATH:+:$PYTHONPATH}
export LD_LIBRARY_PATH=/path/to/magicbot-z1_sdk-1.2.x/lib/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

如果系统还需要指定 `libstdc++`，可能还要设置：

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
```

## 运行

主入口：

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

NX 上推荐使用：

```bash
./run_nx.sh
```

`run_nx.sh` 当前默认假设：

- Conda 安装在 `$HOME/miniconda3`
- 环境名是 `deploy_mimic`
- SDK 位于 `$HOME/ws_small/magicbot-z1_sdk-1.2.x/lib/aarch64`

如果你的本机路径不同，需要先修改脚本。

## 配置

主配置文件：`configs/z1_mimic_23dof.yaml`

关键参数可按下面分组理解：

| 分组 | 字段 | 作用 |
| --- | --- | --- |
| 资源路径 | `policy_path`, `motion_path` | ONNX 策略文件和参考动作文件路径。任一文件缺失都会在启动时报错退出。 |
| 网络 | `local_ip` | 初始化 SDK 时传入的 NX 本机 IP。必须与机器人通信所使用的实际网卡地址一致。 |
| 时序 | `simulation_dt`, `control_decimation` | `simulation_dt` 是底层控制周期；`control_decimation` 表示两次策略推理之间经过多少个底层控制周期。 |
| Motion 锚点 | `motion_anchor_idx` | 参考动作文件中用于姿态对齐的 body 索引。填错通常会导致姿态观测异常、跟踪变差。 |
| 跟踪增益 | `kps`, `kds` | active mimic 跟踪阶段使用的关节 PD 增益，顺序是策略关节顺序。需要与策略导出和真机调参保持一致。 |
| 恢复/默认站姿增益 | `rec_leg_kp`, `rec_leg_kd`, `arm_kp`, `arm_kd`, `waist_kp`, `waist_kd`, `head_kp`, `head_kd` | 默认站姿和插值恢复阶段使用的增益。腿使用 recovery 增益，手臂、腰和头使用各自配置的 SDK 分组增益。 |
| 默认姿态 | `default_leg_angles`, `default_leg_pose_offset`, `default_arm_angles`, `default_waist_angles`, `default_head_angles` | 启动插值和默认站姿保持时使用的目标角。`default_leg_pose_offset` 会按 SDK 腿关节顺序叠加到 `default_leg_angles` 上。 |
| 关节模式 | `leg_mode`, `arm_mode`, `waist_mode`, `head_mode` | 发布控制命令时发送给各关节组的 SDK operation mode。 |
| 额外阻尼 | `extra_kds` | active control 时附加给腿部关节的额外阻尼项。保持为零可避免进入 SDK 踝关节 torque-mode 分支。 |
| 默认站姿过渡 | `interp_duration`, `recovery_gain_ramp`, `recovery_gain_ramp_start`, `recovery_gain_ramp_end`, `recovery_kp_scale` | 控制机器人从当前姿态过渡到默认站姿的时长，以及过渡过程中增益如何渐增。 |
| 安全限制 | `action_clip`, `hip_roll_action_clip`, `torque_clip` | 对原始策略输出和 PD 力矩的可选裁剪限制，适合真机 bring-up 时抑制过激动作。 |

`--config` 传入的文件名会按 `configs/` 目录解析，例如：

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

## 关节索引顺序

`kps` 和 `kds` 都按照 policy joint order 排列。调 PD 参数时，先找到 policy 中的索引，再对照对应的 SDK 关节组和组内索引。

| Policy 索引 | Policy 关节名 | SDK 组 / 组内索引 |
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

## 时序说明

当前默认配置中：

- `simulation_dt: 0.002`
- `control_decimation: 10`

这意味着：

- 底层控制命令发布周期是 0.002 秒
- 策略和里程计推理每 10 个控制周期执行一次，也就是 50 Hz

## 安全说明

- 程序会将机器人切换到低层控制模式。
- 键盘 `Space` 或手柄 `LB + RB` 会触发急停行为。
- 程序退出时会先进入 damping / 零力矩相关处理，再断开连接。
- 在真实机器人上部署前，应先确认增益、默认姿态和速度限制参数是否合理。

## 项目结构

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

## 输入控制

如果 stdin 是交互式 TTY，代码会优先使用 SSH 键盘控制；否则回退到手柄输入。

### SSH 键盘控制

在前台 SSH 终端运行时，可用按键如下：

- `J`：触发启动，从零力矩进入默认姿态
- `K`：进入主动控制
- `X`：停止主动控制循环
- `Space`：急停

如果程序异常退出后终端状态异常，可以执行：

```bash
stty sane
```

### 手柄控制

手柄输入逻辑位于 `gamepad_reader_btp.py`。

行为如下：

- 左摇杆：平面速度
- 右侧轴：偏航角速度
- `LB + RB`：急停
- `A/B/X/Y` 按钮会传递到控制器状态机

可以单独测试手柄读取：

```bash
python gamepad_reader_btp.py
```

## 常见问题

- `FileNotFoundError`：检查 `policy/policy.onnx` 和 `motion/simple_dance.npz`
- 无法连接机器人：检查 `local_ip` 和 NX 侧控制栈
- 没有手柄：程序已支持键盘回退控制
