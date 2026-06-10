# deploy_mimic

Z1 真机部署工程，用于运行 **magicbot-z1-mimic**（BeyondMimic）导出的 `policy.onnx`，观测与 PD 增益逻辑与 `scripts/sim2sim_mujoco.py` 一致。

> **目标部署路径**：`/home/eame/ws_small/deploy_mimic`  
> 当前开发机无 `/home/eame` 写权限，代码先放在 `/home/sean/ws_small/deploy_mimic`。上机时整目录拷贝即可：
>
> ```bash
> rsync -av /home/sean/ws_small/deploy_mimic/ eame@<robot-ip>:/home/eame/ws_small/deploy_mimic/
> ```

## 依赖

- Python 3.10
- MagicBot Z1 SDK（`magicbot_z1_python`）
- Logitech F710 手柄（可选，用于启停与安全）

### Conda 环境

```bash
conda env create -f deploy_mimic.yaml -n deploy_mimic
conda activate deploy_mimic
pip install onnx onnxruntime
```

### SDK 环境变量

```bash
export PYTHONPATH=/opt/magic_robotics/magic_z1_sdk/lib:$PYTHONPATH
export LD_LIBRARY_PATH=/opt/magic_robotics/magic_z1_sdk/lib:$LD_LIBRARY_PATH
# 或本地 SDK 路径：
# export PYTHONPATH=/home/sean/ws_small/magicbot-z1_sdk/lib/x86_64:$PYTHONPATH
# export LD_LIBRARY_PATH=/home/sean/ws_small/magicbot-z1_sdk/lib/x86_64:$LD_LIBRARY_PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:$LD_PRELOAD
export PYTHONPATH=/home/sean/ws_small/magicbot-z1_sdk-1.2.x/lib/x86_64:$PYTHONPATH
export LD_LIBRARY_PATH=/home/sean/ws_small/magicbot-z1_sdk-1.2.x/lib/x86_64:$LD_LIBRARY_PATH
```

## 文件准备

将训练导出的文件放到对应目录（已提供符号链接示例）：


| 路径                        | 说明                       |
| ------------------------- | ------------------------ |
| `policy/policy.onnx`      | 带 Isaac Lab metadata 的策略 |
| `motion/simple_dance.npz` | 参考动作（command 来源）         |


## 运行

```bash
cd /home/sean/ws_small/deploy_mimic
python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
```

### 手柄流程


| 按键        | 动作                 |
| --------- | ------------------ |
| **A**     | 零力矩 → 插值到默认站姿      |
| **B**     | 默认站姿 → 开始 mimic 跟踪 |
| **Y**     | 停止 mimic，回到默认站姿    |
| **LB+RB** | 急停                 |


## 观测布局（124 维）

与 MuJoCo sim2sim 相同：

```
command (46) | motion_anchor_ori_b (6) | base_ang_vel (3) |
joint_pos_rel (23) | joint_vel (23) | actions (23)
```

- **command**：当前 motion 帧的 `joint_pos` + `joint_vel`（Isaac 关节序）
- **motion_anchor_ori_b**：机器人 `torso_link` 相对参考 anchor 的 6D 姿态  
真机用 **pelvis IMU 四元数 × waist_yaw** 近似 torso 朝向  
按 B 启动时 `motion_yaw_align` 将 motion 起始 yaw 对齐到当前机体朝向（同 sim2sim inherit yaw）
- **base_ang_vel**：body IMU 角速度（机体坐标系）
- **joint_pos_rel / joint_vel**：23 个策略关节的状态（相对 default_joint_pos）
- **actions**：上一帧策略输出

## 控制

- 底层 500 Hz（`simulation_dt=0.002`）位置控制
- 策略 50 Hz（`control_decimation=10`）
- 各关节 `kp/kd/action_scale/default_joint_pos` 从 ONNX metadata 读取
- 未纳入 23 DoF 策略的 arm 关节（每侧 wrist 后 2 个）保持配置默认角

## 配置

主配置：`configs/z1_mimic_23dof.yaml`

- `motion_anchor_idx: 7` — `simple_dance.npz` 中 `torso_link` 的 body 索引
- `motion_yaw_align: true` — 按 B 时对齐 motion/robot 初始 yaw，避免先转 90° 再跟动作
- `local_ip` — 与机器人通信的本机 IP
- `default_*_angles` — SDK 关节序下的恢复姿态
- `default_pose_gain_mode` — 默认站姿 PD：`hybrid`（腿 rec_leg_kp + 臂 mimic kps，仿真触地站立）；`mimic` / `recovery`
- `recovery_gain_ramp` — 插值时 kp/kd 从 `recovery_gain_ramp_start` 渐增至 `recovery_gain_ramp_end`

## 项目结构

```
deploy_mimic/
├── deploy_mimic_z1.py      # 主程序
├── config_mimic.py         # YAML 配置加载
├── configs/z1_mimic_23dof.yaml
├── utils/
│   ├── math_utils.py       # 四元数 / 6D 旋转
│   ├── motion.py           # .npz 动作加载
│   └── joint_mapping.py    # Isaac ↔ SDK 关节映射
├── gamepad_reader_btp.py
├── policy/policy.onnx
└── motion/simple_dance.npz
```

## 调试建议

1. 先在 MuJoCo 跑通：`magicbot-mimic/scripts/sim2sim_mujoco.py`
2. 真机先用 `--hold_default` 等价流程：只走「零力矩 → 默认站姿」，确认 PD 稳定
3. 若 anchor 观测异常，检查 `motion_anchor_idx` 是否与 `.npz` body 轴一致

