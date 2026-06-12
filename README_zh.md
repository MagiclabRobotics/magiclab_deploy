# deploy_mimic

Z1 真机部署工程，用于运行 `magicbot-z1-mimic`（BeyondMimic）导出的 `policy.onnx`。

中文 | [English](README.md)

## 目录

- [概览](#概览)
- [快速开始](#快速开始)
- [依赖](#依赖)
- [运行](#运行)
- [配置](#配置)
- [项目结构](#项目结构)
- [常见问题](#常见问题)

## 概览

本项目在真机 Z1 上运行策略，观测布局与 `scripts/sim2sim_mujoco.py` 保持一致，长度为 124 维。

控制流程：

`零力矩 -> 默认站姿 -> mimic 跟踪`

## 快速开始

```bash
cd /home/eame/ws_small/deploy_mimic
./run_nx.sh
```

## 依赖

- Python 3.10
- MagicBot Z1 SDK (`magicbot_z1_python`)
- 可选手柄，用于启动/停止/急停

## 运行

主入口：

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

NX 上推荐使用：

```bash
./run_nx.sh
```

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
| 额外阻尼 | `extra_kds` | active control 时附加给腿部关节的额外阻尼项。通常保持为零，以避免进入 SDK 的踝关节 torque-mode 分支。 |
| 默认站姿过渡 | `interp_duration`, `recovery_gain_ramp`, `recovery_gain_ramp_start`, `recovery_gain_ramp_end`, `recovery_kp_scale` | 控制机器人从当前姿态过渡到默认站姿的时长，以及过渡过程中增益如何渐增。 |
| 安全限制 | `action_clip`, `hip_roll_action_clip`, `torque_clip` | 对原始策略输出和 PD 力矩的可选裁剪限制，适合真机 bring-up 时抑制过激动作。 |

`--config` 传入的文件名会按 `configs/` 目录解析，例如：

```bash
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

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

## 常见问题

- `FileNotFoundError`：检查 `policy/policy.onnx` 和 `motion/simple_dance.npz`
- 无法连接机器人：检查 `local_ip` 和 NX 侧控制栈
- 没有手柄：程序已支持键盘回退控制
