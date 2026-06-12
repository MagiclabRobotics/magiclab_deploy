import numpy as np
import yaml

class Config:
    def __init__(self, file_path) -> None:
        with open(file_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        self.policy_path = config["policy_path"]
        self.odom_path = config["odom_path"]

        self.simulation_duration = config["simulation_duration"]
        self.simulation_dt = config["simulation_dt"]
        self.control_dt = config["simulation_dt"]
        self.control_decimation = config["control_decimation"]

        self.leg_mode = np.array(config["leg_mode"], dtype=np.int32)
        self.leg_kp = np.array(config["kps"], dtype=np.float32)
        self.leg_kd = np.array(config["kds"], dtype=np.float32)
        self.leg_extra_kd = np.array(config["extra_kd"], dtype=np.float32)
        self.rec_leg_kp = np.array(config["rec_leg_kp"], dtype=np.float32)
        self.rec_leg_kd = np.array(config["rec_leg_kd"], dtype=np.float32)
        self.default_leg_angles = np.array(config["default_angles"], dtype=np.float32)

        self.arm_mode = np.array(config["upper_arm_mode"], dtype=np.int32)
        self.arm_kp = np.array(config["upper_arm_kp"], dtype=np.float32)
        self.arm_kd = np.array(config["upper_arm_kd"], dtype=np.float32)
        self.default_arm_angles = np.array(config["default_arm_angles"], dtype=np.float32)

        self.waist_mode = np.array(config["upper_waist_mode"], dtype=np.int32)
        self.waist_kp = np.array(config["upper_waist_kp"], dtype=np.float32)
        self.waist_kd = np.array(config["upper_waist_kd"], dtype=np.float32)
        self.default_waist_angles = np.array(config["default_waist_angles"], dtype=np.float32)

        self.head_mode = np.array(config["upper_head_mode"], dtype=np.int32)
        self.head_kp = np.array(config["upper_head_kp"], dtype=np.float32)
        self.head_kd = np.array(config["upper_head_kd"], dtype=np.float32)
        self.default_head_angles = np.array(config["default_head_angles"], dtype=np.float32)

        self.lin_vel_scale = config["lin_vel_scale"]
        self.ang_vel_scale = config["ang_vel_scale"]
        self.rpy_scale = config["rpy_scale"]
        self.dof_pos_scale = config["dof_pos_scale"]
        self.dof_vel_scale = config["dof_vel_scale"]
        self.action_scale = config["action_scale"]
        self.cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        self.num_actions = config["num_actions"]
        self.num_odom_output = config["num_odom_output"]
        self.num_obs = config["num_obs"]
        self.num_odom_obs = config["num_odom_obs"]

        self.cmd_init = np.array(config["cmd_init"], dtype=np.float32)
        # Set gait cycle time (default 0.7s, can be added to config if needed)
        self.cycle_time = config.get("cycle_time", 0.7)
        self.his_obs = config["his_obs"]
        self.his_odom_obs = config["his_odom_obs"]
        self.controller_scale = config["controller_scale"]
        self.observation_use_gait_phase = config.get("observation_use_gait_phase", True)
        self.interp_duration = config.get("interp_duration", 2.0)
        self.recovery_gain_ramp = config.get("recovery_gain_ramp", True)
        self.recovery_gain_ramp_start = config.get("recovery_gain_ramp_start", 0.15)
        self.recovery_gain_ramp_end = config.get("recovery_gain_ramp_end", 1.0)
        self.recovery_kp_scale = config.get("recovery_kp_scale", 1.0)

        # low-level cmd regulate (xy/yaw priority + vel/acc limit)
        self.xy_yaw_vel_max = np.array(config.get("xy_yaw_vel_max"), dtype=np.float32)
        self.xy_yaw_vel_min = np.array(config.get("xy_yaw_vel_min"), dtype=np.float32)
        self.xy_yaw_acc_max = np.array(config.get("xy_yaw_acc_max"), dtype=np.float32)
        self.xy_yaw_acc_min = np.array(config.get("xy_yaw_acc_min"), dtype=np.float32)
        self.xy_yaw_weight = np.array(config.get("xy_yaw_weight"), dtype=np.float32)
        self.xy_yaw_priority = np.array(config.get("xy_yaw_priority"), dtype=np.int32)