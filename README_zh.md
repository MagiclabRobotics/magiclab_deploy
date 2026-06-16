# MagicLab Z1 部署说明

[English Version](./README.md)

本仓库用于 MagicLab Z1 机器人的低层实机部署，主要包含：

- 一个 ONNX 步态策略网络
- 一个 ONNX 里程计网络
- `magicbot-z1` SDK
- SSH 键盘输入或兼容手柄输入

主入口为 [deploy_real_z1.py](/home/sean/ws_small/magiclab_deploy/deploy_real_z1.py)，运行参数来自 [configs/z1_12dof.yaml](/home/sean/ws_small/magiclab_deploy/configs/z1_12dof.yaml)。

## 项目结构

- [deploy_real_z1.py](/home/sean/ws_small/magiclab_deploy/deploy_real_z1.py)：机器人连接、状态机、策略推理、关节命令下发
- [config_z1.py](/home/sean/ws_small/magiclab_deploy/config_z1.py)：YAML 配置加载器
- [configs/z1_12dof.yaml](/home/sean/ws_small/magiclab_deploy/configs/z1_12dof.yaml)：12 自由度部署配置
- [gamepad_reader_btp.py](/home/sean/ws_small/magiclab_deploy/gamepad_reader_btp.py)：手柄输入读取
- [run_nx.sh](/home/sean/ws_small/magiclab_deploy/run_nx.sh)：Jetson / aarch64 运行脚本
- [magiclab_deploy.yaml](/home/sean/ws_small/magiclab_deploy/magiclab_deploy.yaml)：Conda 环境文件

## 关节索引顺序

调 `kps`、`kds`、`extra_kd`、`default_angles` 等参数时，数组下标就是控制器实际使用的关节顺序。

控制器里关节是按分组发送和读取的，顺序如下：


| 分组  | 数组字段                                                                               | 索引范围     | 说明                           |
| --- | ---------------------------------------------------------------------------------- | -------- | ---------------------------- |
| 腿部  | `leg_mode`, `kps`, `kds`, `extra_kd`, `rec_leg_kp`, `rec_leg_kd`, `default_angles` | `0 ~ 11` | 12 个腿部关节，所有腿部相关参数都按这个顺序一一对应。 |
| 上臂  | `upper_arm_mode`, `upper_arm_kp`, `upper_arm_kd`, `default_arm_angles`             | `0 ~ 9`  | 10 个上肢关节，调节手臂 PD 参数时按该顺序查找。  |
| 腰部  | `upper_waist_mode`, `upper_waist_kp`, `upper_waist_kd`, `default_waist_angles`     | `0`      | 1 个腰部关节。                     |
| 头部  | `upper_head_mode`, `upper_head_kp`, `upper_head_kd`, `default_head_angles`         | `0 ~ 1`  | 2 个头部关节。                     |


如果你要快速对应某个参数位，可以直接把配置文件里的数组当成关节索引表使用。例如：

- `default_angles[3]` 就是腿部第 4 个关节的默认角度
- `kps[3]`、`kds[3]`、`extra_kd[3]` 对应同一个腿部关节
- `default_arm_angles[0]` 是上臂第 1 个关节的默认角度
- `default_head_angles[1]` 是头部第 2 个关节的默认角度

## 运行前要求

你需要准备：

- Python 3.10
- Conda
- 本地可用的 `magicbot-z1` SDK
- 配置文件中引用的 ONNX 策略和里程计模型
- 与代码中本机 IP 相匹配的机器人网络环境

当前控制器里写死的本机 IP 位于 [deploy_real_z1.py](/home/sean/ws_small/magiclab_deploy/deploy_real_z1.py:437)：

- `192.168.54.111`

如果你的部署机器网络配置不同，运行前需要先修改。

## 环境安装

使用 [magiclab_deploy.yaml](/home/sean/ws_small/magiclab_deploy/magiclab_deploy.yaml) 创建 Conda 环境：

```bash
conda env create -f magiclab_deploy.yaml
conda activate deploy_walk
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

如果你的系统需要指定 `libstdc++`，还可能需要：

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
```

## 模型文件

当前部署配置默认指向：

- `policy/z1_12dof/policy_78_1211_14000.onnx`
- `policy/z1_12dof/odom_78_1211_14000.onnx`

如果你修改了模型文件名或目录，需要同步更新 [configs/z1_12dof.yaml](/home/sean/ws_small/magiclab_deploy/configs/z1_12dof.yaml:1)。

## 运行方式

在仓库根目录直接运行：

```bash
python deploy_real_z1.py --config z1_12dof.yaml
```

或者在 aarch64 环境下使用辅助脚本：

```bash
bash run_nx.sh
```

`run_nx.sh` 当前默认假设：

- Conda 安装在 `$HOME/miniconda3`
- 环境名是 `magiclab_deploy`
- SDK 位于 `$HOME/ws_small/magicbot-z1_sdk-1.2.x/lib/aarch64`

这和 [magiclab_deploy.yaml](/home/sean/ws_small/magiclab_deploy/magiclab_deploy.yaml) 当前创建的环境名 `z1_deploy` 并不一致。使用脚本前，需要先统一环境名或修改脚本。

## 控制流程

控制器主要经过以下状态：

1. `ZERO_TORQUE`
2. `DEFAULT_POSITION`
3. `ACTIVE_CONTROL`
4. `DAMPING`

启动流程如下：

1. 连接机器人，并切换到低层控制模式。
2. 等待 IMU 和关节状态消息。
3. 在零力矩状态下等待启动指令。
4. 插值移动到默认姿态。
5. 等待进入主动控制的指令。
6. 运行策略推理，并持续下发关节命令。

## 输入设备

如果 stdin 是交互式 TTY，代码会优先使用 SSH 键盘控制；否则回退到手柄输入。

### SSH 键盘控制

在前台 SSH 终端运行时，可用按键如下：

- `W/S`：前进 / 后退
- `A/D`：左移 / 右移
- `Q/E`：左转 / 右转
- `Z`：将当前速度指令清零
- `J`：触发启动，从零力矩进入默认姿态
- `K`：进入主动控制
- `X`：停止主动控制循环
- `Space`：急停

如果程序异常退出后终端状态异常，可以执行：

```bash
stty sane
```

### 手柄控制

手柄输入逻辑位于 [gamepad_reader_btp.py](/home/sean/ws_small/magiclab_deploy/gamepad_reader_btp.py)。

行为如下：

- 左摇杆：平面速度
- 右侧轴：偏航角速度
- `LB + RB`：急停
- ABXY 按钮会传递到控制器状态机

可以单独测试手柄读取：

```bash
python gamepad_reader_btp.py
```

## 配置说明

主配置文件是 [configs/z1_12dof.yaml](/home/sean/ws_small/magiclab_deploy/configs/z1_12dof.yaml)。

下面这张表概括了主要参数分组及其作用：


| 参数组    | 关键字段                                                                                                                             | 作用说明                                                                                                              |
| ------ | -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 模型路径   | `policy_path`, `odom_path`                                                                                                       | 分别指定步态策略 ONNX 模型和里程计 ONNX 模型的文件路径。任一文件缺失都会导致程序启动失败。                                                               |
| 时间参数   | `simulation_dt`, `control_decimation`, `cycle_time`                                                                              | `simulation_dt` 是低层控制循环周期；`control_decimation` 决定两次策略 / 里程计推理之间间隔多少个低层周期；`cycle_time` 用于生成步态相位特征的周期。              |
| 腿部增益   | `leg_mode`, `kps`, `kds`, `extra_kd`, `rec_leg_kp`, `rec_leg_kd`                                                                 | `kps`、`kds` 用于主动控制阶段；`extra_kd` 会作为额外阻尼项发送给腿部关节，用以进入ankle_torque控制分支；`rec_leg_kp`、`rec_leg_kd` 用于进入默认姿态和默认姿态保持阶段。 |
| 默认姿态   | `default_angles`, `default_arm_angles`, `default_waist_angles`, `default_head_angles`                                            | 这些参数定义机器人启动插值、默认姿态保持以及动作基准位。腿部策略输出会叠加在 `default_angles` 之上。                                                       |
| 观测维度   | `num_actions`, `num_odom_output`, `num_obs`, `num_odom_obs`, `his_obs`, `his_odom_obs`                                           | 用于定义 ONNX 模型输入输出张量形状。`num_obs` 和 `num_odom_obs` 是单帧维度，`his_obs` 和 `his_odom_obs` 表示历史帧堆叠长度。                       |
| 缩放参数   | `lin_vel_scale`, `ang_vel_scale`, `rpy_scale`, `dof_pos_scale`, `dof_vel_scale`, `action_scale`, `cmd_scale`, `controller_scale` | 这些参数决定机器人原始状态、用户指令和策略输出在进入模型或转换为目标命令前如何缩放。设置不合理通常会导致跟踪差或动作不稳定。                                                    |
| 指令限制   | `xy_yaw_vel_max`, `xy_yaw_vel_min`, `xy_yaw_acc_max`, `xy_yaw_acc_min`, `xy_yaw_weight`, `xy_yaw_priority`                       | 用于在用户指令进入策略前做速度和加速度限制。`priority` 和 `weight` 决定当 x / y / yaw 多轴同时竞争限制额度时，各轴如何被压缩。                                  |
| 步态相位特征 | `observation_use_gait_phase`                                                                                                     | 控制是否在策略观测中加入 gait phase 的正弦 / 余弦特征。这个开关必须与策略模型输入格式保持一致。                                                           |
| 默认姿态过渡 | `interp_duration`, `recovery_gain_ramp`, `recovery_gain_ramp_start`, `recovery_gain_ramp_end`, `recovery_kp_scale`               | 控制机器人从当前姿态过渡到默认姿态的方式。`interp_duration` 决定过渡时长，后面的恢复增益参数决定过渡过程中关节增益如何逐步拉起。                                         |
| 初始指令   | `cmd_init`                                                                                                                       | 控制器启动或重置内部状态时使用的初始指令向量，格式为 `[vx, vy, yaw]`。                                                                       |


传给 `--config` 的文件名会相对于 `configs/` 目录解析，例如：

```bash
python deploy_real_z1.py --config z1_12dof.yaml
```

## 时序说明

当前默认配置中：

- `simulation_dt: 0.002`
- `control_decimation: 5`

这意味着：

- 控制命令发布周期是 0.002 秒
- 策略和里程计推理每 5 个控制周期执行一次，也就是 50 Hz

## 安全说明

- 程序会将机器人切换到低层控制模式。
- 键盘 `Space` 或手柄 `LB + RB` 会触发急停行为。
- 程序退出时会先进入 damping / 零力矩相关处理，再断开连接。
- 在真实机器人上部署前，应先确认增益、默认姿态和速度限制参数是否合理。

## 常见问题

### 找不到 ONNX 文件

检查 [configs/z1_12dof.yaml](/home/sean/ws_small/magiclab_deploy/configs/z1_12dof.yaml:1) 中的模型路径是否正确。

### SDK 导入失败或动态库报错

检查：

- `PYTHONPATH`
- `LD_LIBRARY_PATH`
- 如果系统需要，检查 `LD_PRELOAD`

### SSH 下没有键盘输入

键盘控制只在 stdin 为交互式 TTY 时生效；否则程序会自动回退到手柄输入。

### 机器人连接失败

检查：

- 机器人网络连接是否正常
- [deploy_real_z1.py](/home/sean/ws_small/magiclab_deploy/deploy_real_z1.py:437) 中写死的本机 IP 是否正确
- SDK 与机器人固件的控制接口是否匹配

