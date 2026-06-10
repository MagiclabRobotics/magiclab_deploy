from __future__ import annotations

import numpy as np
import yaml


class Config:
    def __init__(self, file_path: str) -> None:
        with open(file_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        self.policy_path = config["policy_path"]
        self.motion_path = config["motion_path"]
        self.motion_anchor_idx = int(config.get("motion_anchor_idx", 7))
        self.local_ip = config.get("local_ip", "192.168.54.111")

        self.simulation_dt = float(config["simulation_dt"])
        self.control_dt = self.simulation_dt
        self.control_decimation = int(config["control_decimation"])
        self.policy_dt = self.control_dt * self.control_decimation

        self.leg_mode = np.array(config["leg_mode"], dtype=np.int32)
        self.extra_kds = np.array(config["extra_kds"], dtype=np.float32)
        self.rec_leg_kp = np.array(config["rec_leg_kp"], dtype=np.float32)
        self.rec_leg_kd = np.array(config["rec_leg_kd"], dtype=np.float32)
        self.default_leg_angles = np.array(config["default_leg_angles"], dtype=np.float32)
        leg_pose_offset = config.get("default_leg_pose_offset")
        if leg_pose_offset is not None:
            leg_pose_offset = np.array(leg_pose_offset, dtype=np.float32)
            if leg_pose_offset.shape != self.default_leg_angles.shape:
                raise ValueError(
                    f"default_leg_pose_offset length mismatch: got {leg_pose_offset.shape}, "
                    f"expected {self.default_leg_angles.shape}"
                )
            self.default_leg_angles = self.default_leg_angles + leg_pose_offset

        self.arm_mode = np.array(config["arm_mode"], dtype=np.int32)
        self.arm_kp = np.array(config["arm_kp"], dtype=np.float32)
        self.arm_kd = np.array(config["arm_kd"], dtype=np.float32)
        self.default_arm_angles = np.array(config["default_arm_angles"], dtype=np.float32)

        self.waist_mode = np.array(config["waist_mode"], dtype=np.int32)
        self.waist_kp = np.array(config["waist_kp"], dtype=np.float32)
        self.waist_kd = np.array(config["waist_kd"], dtype=np.float32)
        self.default_waist_angles = np.array(config["default_waist_angles"], dtype=np.float32)

        self.head_mode = np.array(config["head_mode"], dtype=np.int32)
        self.head_kp = np.array(config["head_kp"], dtype=np.float32)
        self.head_kd = np.array(config["head_kd"], dtype=np.float32)
        self.default_head_angles = np.array(config["default_head_angles"], dtype=np.float32)

        self.interp_duration = float(config.get("interp_duration", 2.0))
        self.recovery_gain_ramp = bool(config.get("recovery_gain_ramp", True))
        self.recovery_gain_ramp_start = float(config.get("recovery_gain_ramp_start", 0.2))
        self.recovery_gain_ramp_end = float(config.get("recovery_gain_ramp_end", 1.0))
        self.recovery_kp_scale = float(config.get("recovery_kp_scale", 1.0))
        if "default_pose_gain_mode" in config:
            self.default_pose_gain_mode = str(config["default_pose_gain_mode"]).strip().lower()
        else:
            self.default_pose_gain_mode = "mimic" if config.get("default_pose_use_mimic_gains", True) else "recovery"
        if self.default_pose_gain_mode not in ("mimic", "recovery", "hybrid"):
            raise ValueError(f"default_pose_gain_mode must be mimic|recovery|hybrid, got {self.default_pose_gain_mode!r}")

        # Match magicbot-mimic/scripts/sim2sim_mujoco.py (--action_clip / --torque_clip, default off).
        ac = config.get("action_clip")
        self.action_clip = None if ac is None else float(ac)
        hrac = config.get("hip_roll_action_clip")
        self.hip_roll_action_clip = None if hrac is None else float(hrac)

        tc = config.get("torque_clip", config.get("tau_max"))
        self.torque_clip = None if tc is None else float(tc)

        self.kps = np.array(config["kps"], dtype=np.float32)
        self.kds = np.array(config["kds"], dtype=np.float32)

        self.debug_steps = int(config.get("debug_steps", 0))
        self.policy_log_steps = int(config.get("policy_log_steps", 10))

        self.num_obs = 124
        self.num_actions = 23
