"""Deploy a magicbot-z1-mimic (BeyondMimic) policy.onnx on the real Z1 robot.

Observation layout (124,) matches ``scripts/sim2sim_mujoco.py`` / Isaac Lab:

    obs = [ command (46) | motion_anchor_ori_b (6) | base_ang_vel (3) |
            joint_pos_rel (23) | joint_vel (23) | actions (23) ]

Control flow mirrors ``magiclab_deploy_python/deploy_real_z1.py``:
  zero torque -> interpolate to default -> wait for start -> active mimic loop.

Usage:
    python deploy_mimic_z1.py --config z1_mimic_23dof.yaml
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import signal
import sys
import threading
import time
from enum import Enum

import magicbot_z1_python as magicbot
import numpy as np
import onnx
import onnxruntime as ort

import gamepad_reader_btp
from config_mimic import Config
from utils.joint_mapping import NUM_POLICY_JOINTS, POLICY_JOINT_NAMES, POLICY_TO_SDK
from utils.math_utils import (
    quat_mul,
    quat_relative,
    quat_to_rpy,
    quat_to_rotmat,
    rotmat_to_6d,
    yaw_from_quat,
)
from utils.motion import Motion

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(PROJECT_ROOT, "log.txt")
LOG_CSV_PATH = os.path.join(PROJECT_ROOT, "log.csv")

running = True


OBS55_COLUMN_NAMES = (
    [f"cmd_joint_pos/{name}" for name in POLICY_JOINT_NAMES]
    + [f"cmd_joint_vel/{name}" for name in POLICY_JOINT_NAMES]
    + [
        "motion_anchor_ori_6d/x1",
        "motion_anchor_ori_6d/y1",
        "motion_anchor_ori_6d/z1",
        "motion_anchor_ori_6d/x2",
        "motion_anchor_ori_6d/y2",
        "motion_anchor_ori_6d/z2",
        "base_ang_vel/x",
        "base_ang_vel/y",
        "base_ang_vel/z",
    ]
)

OBS_FULL_EXTRA_COLUMN_NAMES = (
    [f"joint_pos_rel/{name}" for name in POLICY_JOINT_NAMES]
    + [f"joint_vel/{name}" for name in POLICY_JOINT_NAMES]
    + [f"last_action/{name}" for name in POLICY_JOINT_NAMES]
)

CONTROL_DEBUG_COLUMN_NAMES = (
    [f"target_q/{name}" for name in POLICY_JOINT_NAMES]
    + [f"cmd_q/{name}" for name in POLICY_JOINT_NAMES]
    + [f"tau_pd/{name}" for name in POLICY_JOINT_NAMES]
)

ANCHOR_QUAT_COLUMN_NAMES = (
    [f"robot_anchor_quat/{axis}" for axis in ("w", "x", "y", "z")]
    + [f"motion_anchor_quat_raw/{axis}" for axis in ("w", "x", "y", "z")]
    + [f"motion_anchor_quat_aligned/{axis}" for axis in ("w", "x", "y", "z")]
    + [f"anchor_rel_quat/{axis}" for axis in ("w", "x", "y", "z")]
)


class _Tee:
    """Write to log file and the original stream."""

    def __init__(self, log_file, stream):
        self._log_file = log_file
        self._stream = stream

    def write(self, data):
        if data:
            self._log_file.write(data)
            self._log_file.flush()
            self._stream.write(data)
            self._stream.flush()

    def flush(self):
        self._log_file.flush()
        self._stream.flush()

    def fileno(self):
        return self._stream.fileno()

    def isatty(self):
        return self._stream.isatty()


def setup_project_logging() -> None:
    log_file = open(LOG_PATH, "w", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(log_file, sys.stdout)
    sys.stderr = _Tee(log_file, sys.stderr)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.info("Logging to %s", LOG_PATH)




class ControllerState(Enum):
    ZERO_TORQUE = 0
    MOVE_TO_DEFAULT = 1
    DEFAULT_POSITION = 2
    ACTIVE_CONTROL = 3
    DAMPING = 4


def parse_csv_list(s: str, dtype=str):
    return [dtype(x) for x in s.split(",") if x != ""]


def load_policy_metadata(onnx_path: str) -> dict:
    model = onnx.load(onnx_path)
    return {p.key: p.value for p in model.metadata_props}


def signal_handler(signum, frame):
    global running
    running = False
    logging.info("Received interrupt signal (%s), exiting...", signum)
    sys.exit(0)


class MimicZ1Controller:
    def __init__(self, config: Config):
        self.config = config
        self.robot = None
        self.controller = None
        self.state = ControllerState.ZERO_TORQUE

        if not os.path.exists(config.policy_path):
            raise FileNotFoundError(f"Policy file not found: {config.policy_path}")
        if not os.path.exists(config.motion_path):
            raise FileNotFoundError(f"Motion file not found: {config.motion_path}")

        md = load_policy_metadata(config.policy_path)
        meta_joint_names = parse_csv_list(md["joint_names"])
        if meta_joint_names != POLICY_JOINT_NAMES:
            logging.warning(
                "ONNX joint_names differ from expected mapping; using SDK map anyway.\n"
                "  ONNX: %s",
                meta_joint_names,
            )

        self.action_scale = np.array(parse_csv_list(md["action_scale"], float), dtype=np.float32)
        self.default_q = np.array(parse_csv_list(md["default_joint_pos"], float), dtype=np.float32)
        self.anchor_body_name = md.get("anchor_body_name", "torso_link").strip()
        assert len(self.default_q) == NUM_POLICY_JOINTS
        assert len(config.kps) == NUM_POLICY_JOINTS
        assert len(config.kds) == NUM_POLICY_JOINTS
        assert len(config.extra_kds) == magicbot.LEG_JOINT_NUM

        self.zero_extra_kds = np.zeros(magicbot.LEG_JOINT_NUM, dtype=np.float32)

        self.policy_session = ort.InferenceSession(config.policy_path, providers=["CPUExecutionProvider"])
        self.policy_input_name = self.policy_session.get_inputs()[0].name
        logging.info("Policy ONNX loaded: input=%s", self.policy_session.get_inputs()[0].shape)

        self.motion = Motion(config.motion_path, anchor_body_index=config.motion_anchor_idx)
        self.motion_dt = 1.0 / self.motion.fps
        self.motion_steps_per_policy = max(1, int(round(config.policy_dt / self.motion_dt)))
        self.motion_world_align_quat = None
        logging.info(
            "Motion fps=%d T=%d anchor_idx=%d steps_per_policy=%d anchor_body=%s",
            self.motion.fps,
            self.motion.T,
            self.motion.anchor_idx,
            self.motion_steps_per_policy,
            self.anchor_body_name,
        )

        self.last_action = np.zeros(NUM_POLICY_JOINTS, dtype=np.float32)
        self.target_q = self.default_q.copy()
        self.motion_t = 0
        self.counter = 0
        self.policy_step = 0
        self.next_policy_leg_seq: int | None = None

        self.leg_joint_state = None
        self.arm_joint_state = None
        self.waist_joint_state = None
        self.head_joint_state = None
        self.body_imu_data = None

        self.e_stop_active = False
        self._leg_state_t: float | None = None
        self._arm_state_t: float | None = None
        self._waist_state_t: float | None = None
        self._imu_state_t: float | None = None
        self._leg_state_seq = 0
        self._csv_file = None
        self._csv_writer = None
        self.cmd_btn = (False, False, False, False)
        self.gamepad = gamepad_reader_btp.Gamepad()
        self.joystick_thread = None
        self.joystick_running = True

        self._init_obs_csv()
        self._init_sdk_arrays()
        logging.info("Default pose PD mode: %s", self.config.default_pose_gain_mode)
        logging.info("Default leg pose: %s", np.array2string(self.default_leg, precision=3, separator=", "))
        self.initialize_robot()

    def _validate_config_dimensions(self) -> None:
        expected = {
            "default_leg_angles": magicbot.LEG_JOINT_NUM,
            "rec_leg_kp": magicbot.LEG_JOINT_NUM,
            "rec_leg_kd": magicbot.LEG_JOINT_NUM,
            "extra_kds": magicbot.LEG_JOINT_NUM,
            "arm_mode": magicbot.ARM_JOINT_NUM,
            "arm_kp": magicbot.ARM_JOINT_NUM,
            "arm_kd": magicbot.ARM_JOINT_NUM,
            "default_arm_angles": magicbot.ARM_JOINT_NUM,
            "waist_mode": magicbot.WAIST_JOINT_NUM,
            "waist_kp": magicbot.WAIST_JOINT_NUM,
            "waist_kd": magicbot.WAIST_JOINT_NUM,
            "default_waist_angles": magicbot.WAIST_JOINT_NUM,
            "head_mode": magicbot.HEAD_JOINT_NUM,
            "head_kp": magicbot.HEAD_JOINT_NUM,
            "head_kd": magicbot.HEAD_JOINT_NUM,
            "default_head_angles": magicbot.HEAD_JOINT_NUM,
        }
        for name, want in expected.items():
            got = len(getattr(self.config, name))
            if got != want:
                raise ValueError(f"Config {name} length mismatch: got {got}, expected {want}")

        bad_map = [
            f"{POLICY_JOINT_NAMES[i]}->{group}[{idx}]"
            for i, (group, idx) in enumerate(POLICY_TO_SDK)
            if (group == "leg" and idx >= magicbot.LEG_JOINT_NUM)
            or (group == "arm" and idx >= magicbot.ARM_JOINT_NUM)
            or (group == "waist" and idx >= magicbot.WAIST_JOINT_NUM)
        ]
        if bad_map:
            raise ValueError("Policy-to-SDK mapping exceeds robot joint count: " + ", ".join(bad_map))

    def _init_sdk_arrays(self):
        self._validate_config_dimensions()
        n_leg = magicbot.LEG_JOINT_NUM
        n_arm = magicbot.ARM_JOINT_NUM
        n_waist = magicbot.WAIST_JOINT_NUM
        n_head = magicbot.HEAD_JOINT_NUM

        self.leg_kp_sdk = np.zeros(n_leg, dtype=np.float32)
        self.leg_kd_sdk = np.zeros(n_leg, dtype=np.float32)
        self.arm_kp_sdk = self.config.arm_kp.copy()
        self.arm_kd_sdk = self.config.arm_kd.copy()
        self.waist_kp_sdk = self.config.waist_kp.copy()
        self.waist_kd_sdk = self.config.waist_kd.copy()

        for pi, (group, idx) in enumerate(POLICY_TO_SDK):
            if group == "leg":
                self.leg_kp_sdk[idx] = self.config.kps[pi]
                self.leg_kd_sdk[idx] = self.config.kds[pi]
            elif group == "arm":
                self.arm_kp_sdk[idx] = self.config.kps[pi]
                self.arm_kd_sdk[idx] = self.config.kds[pi]
            elif group == "waist":
                self.waist_kp_sdk[idx] = self.config.kps[pi]
                self.waist_kd_sdk[idx] = self.config.kds[pi]

        self.default_leg = self.config.default_leg_angles.copy()
        self.default_arm = self.config.default_arm_angles.copy()
        self.default_waist = self.config.default_waist_angles.copy()
        self.default_head = self.config.default_head_angles.copy()

        self.init_dof_pos_leg = np.zeros(n_leg, dtype=np.float32)
        self.init_dof_pos_arm = np.zeros(n_arm, dtype=np.float32)
        self.init_dof_pos_waist = np.zeros(n_waist, dtype=np.float32)
        self.init_dof_pos_head = np.zeros(n_head, dtype=np.float32)

    def _init_obs_csv(self) -> None:
        self._csv_file = open(LOG_CSV_PATH, "w", encoding="utf-8", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "policy_step",
            "motion_t",
            *OBS55_COLUMN_NAMES,
            *OBS_FULL_EXTRA_COLUMN_NAMES,
            *CONTROL_DEBUG_COLUMN_NAMES,
            *ANCHOR_QUAT_COLUMN_NAMES,
        ])
        self._csv_file.flush()
        logging.info("Logging full policy obs and anchor quats to %s", LOG_CSV_PATH)

    # ------------------------------------------------------------------ SDK ---
    def initialize_robot(self):
        try:
            self.robot = magicbot.MagicRobot()
            if not self.robot.initialize(self.config.local_ip):
                logging.error("Failed to initialize robot SDK")
                return False

            status = self.robot.connect()
            if status.code != magicbot.ErrorCode.OK:
                logging.error("Failed to connect: %s", status.message)
                return False
            logging.info("Connected to robot")

            status = self.robot.set_motion_control_level(magicbot.ControllerLevel.LowLevel)
            if status.code != magicbot.ErrorCode.OK:
                logging.error("Failed to switch to low-level controller: %s", status.message)
                return False

            self.controller = self.robot.get_low_level_motion_controller()
            self.controller.subscribe_body_imu(self.body_imu_callback)
            self.controller.subscribe_leg_state(self.leg_state_callback)
            self.controller.subscribe_arm_state(self.arm_state_callback)
            self.controller.subscribe_waist_state(self.waist_state_callback)
            self.controller.subscribe_head_state(self.head_state_callback)
            self.wait_for_sensor_data()
            logging.info(
                "Joint counts: leg=%d arm=%d waist=%d head=%d",
                magicbot.LEG_JOINT_NUM,
                magicbot.ARM_JOINT_NUM,
                magicbot.WAIST_JOINT_NUM,
                magicbot.HEAD_JOINT_NUM,
            )
            return True
        except Exception as exc:
            logging.error("Robot init error: %s", exc)
            return False

    def wait_for_sensor_data(self):
        logging.info("Waiting for sensor data...")
        while self.leg_joint_state is None or self.body_imu_data is None:
            time.sleep(self.config.control_dt * 10)

    def body_imu_callback(self, imu_data):
        self.body_imu_data = imu_data
        self._imu_state_t = time.perf_counter()

    def leg_state_callback(self, joint_state):
        self.leg_joint_state = joint_state
        self._leg_state_t = time.perf_counter()
        self._leg_state_seq += 1

    def arm_state_callback(self, joint_state):
        self.arm_joint_state = joint_state
        self._arm_state_t = time.perf_counter()

    def waist_state_callback(self, joint_state):
        self.waist_joint_state = joint_state
        self._waist_state_t = time.perf_counter()

    def head_state_callback(self, joint_state):
        self.head_joint_state = joint_state

    def _read_group_arrays(self, joint_state, n_joints):
        q = np.zeros(n_joints, dtype=np.float32)
        qd = np.zeros(n_joints, dtype=np.float32)
        if joint_state is None or joint_state.joints is None:
            return q, qd
        for i in range(min(n_joints, len(joint_state.joints))):
            q[i] = joint_state.joints[i].posL
            qd[i] = joint_state.joints[i].vel
        return q, qd

    def get_policy_joint_state(self):
        leg_q, leg_qd = self._read_group_arrays(self.leg_joint_state, magicbot.LEG_JOINT_NUM)
        arm_q, arm_qd = self._read_group_arrays(self.arm_joint_state, magicbot.ARM_JOINT_NUM)
        waist_q, waist_qd = self._read_group_arrays(self.waist_joint_state, magicbot.WAIST_JOINT_NUM)

        q = np.zeros(NUM_POLICY_JOINTS, dtype=np.float32)
        qd = np.zeros(NUM_POLICY_JOINTS, dtype=np.float32)
        for i, (group, idx) in enumerate(POLICY_TO_SDK):
            if group == "leg":
                q[i], qd[i] = leg_q[idx], leg_qd[idx]
            elif group == "arm":
                q[i], qd[i] = arm_q[idx], arm_qd[idx]
            elif group == "waist":
                q[i], qd[i] = waist_q[idx], waist_qd[idx]
        return q, qd

    def get_imu_data(self):
        ori = np.array(self.body_imu_data.orientation, dtype=np.float32)
        omega = np.array(self.body_imu_data.angular_velocity, dtype=np.float32)
        return ori, omega

    def get_robot_anchor_quat(self) -> np.ndarray:
        anchor_quat, _ = self.get_imu_data()
        return anchor_quat.astype(np.float32)

    def _motion_anchor_quat_aligned(self) -> np.ndarray:
        motion_anchor_quat = self.motion.anchor_quat_at(self.motion_t).astype(np.float32)
        if self.motion_world_align_quat is None:
            return motion_anchor_quat
        return quat_mul(self.motion_world_align_quat, motion_anchor_quat).astype(np.float32)

    # ----------------------------------------------------------- observation ---
    def build_obs(self) -> np.ndarray:
        q, qd = self.get_policy_joint_state()
        _, omega = self.get_imu_data()
        base_ang_vel_b = omega.astype(np.float32)

        robot_anchor_quat = self.get_robot_anchor_quat()
        motion_anchor_quat = self._motion_anchor_quat_aligned()
        q_rel = quat_relative(robot_anchor_quat, motion_anchor_quat)
        motion_anchor_ori_b = rotmat_to_6d(quat_to_rotmat(q_rel)).astype(np.float32)

        m_jp = self.motion.joint_pos_at(self.motion_t).astype(np.float32)
        m_jv = self.motion.joint_vel_at(self.motion_t).astype(np.float32)
        command = np.concatenate([m_jp, m_jv], axis=0)
        joint_pos_rel = q - self.default_q

        obs = np.concatenate(
            [command, motion_anchor_ori_b, base_ang_vel_b, joint_pos_rel, qd, self.last_action],
            axis=0,
        ).astype(np.float32)
        assert obs.shape == (124,)
        return obs

    def set_action(self, action: np.ndarray) -> np.ndarray:
        """Latch policy action -> target_q (mirrors sim2sim_mujoco.MuJoCoZ1Sim2Sim.set_action)."""
        if self.config.action_clip is not None:
            action = np.clip(action, -self.config.action_clip, self.config.action_clip)
        if self.config.hip_roll_action_clip is not None:
            for joint_name in ("left_hip_roll_joint", "right_hip_roll_joint"):
                idx = POLICY_JOINT_NAMES.index(joint_name)
                action[idx] = np.clip(
                    action[idx],
                    -self.config.hip_roll_action_clip,
                    self.config.hip_roll_action_clip,
                )
        self.last_action = action.astype(np.float32)
        self.target_q = self.default_q + self.action_scale * self.last_action
        return self.last_action

    def compute_pd_torque(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """PD torque at current state (mirrors sim2sim_mujoco.MuJoCoZ1Sim2Sim.apply_pd)."""
        tau = self.config.kps * (self.target_q - q) - self.config.kds * qd
        if self.config.torque_clip is not None:
            tau = np.clip(tau, -self.config.torque_clip, self.config.torque_clip)
        return tau

    def command_q_from_pd(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Position targets that realize torque_clip under implicit PD (real-robot send path)."""
        if self.config.torque_clip is None:
            return self.target_q
        tau = self.compute_pd_torque(q, qd)
        return q + (tau + self.config.kds * qd) / self.config.kps

    def log_policy_io(self, step: int, obs: np.ndarray, action: np.ndarray) -> None:
        if step >= self.config.policy_log_steps:
            return
        print(f"========== policy step {step}  motion_t={self.motion_t} ==========")
        print(np.array2string(obs, precision=6, suppress_small=False, max_line_width=100000))
        print(np.array2string(action, precision=6, suppress_small=False, max_line_width=100000))
        print()

    def log_obs55_csv(
        self,
        policy_step: int,
        obs: np.ndarray,
        q: np.ndarray | None = None,
        qd: np.ndarray | None = None,
    ) -> None:
        if self._csv_writer is None:
            return
        if q is None or qd is None:
            q, qd = self.get_policy_joint_state()
        cmd_q = self.command_q_from_pd(q, qd).astype(np.float32)
        tau_pd = self.compute_pd_torque(q, qd).astype(np.float32)
        robot_anchor_quat = self.get_robot_anchor_quat().astype(np.float32)
        motion_anchor_quat_raw = self.motion.anchor_quat_at(self.motion_t).astype(np.float32)
        motion_anchor_quat_aligned = self._motion_anchor_quat_aligned().astype(np.float32)
        anchor_rel_quat = quat_relative(robot_anchor_quat, motion_anchor_quat_aligned).astype(np.float32)
        row = [
            policy_step,
            self.motion_t,
            *obs[:55].astype(float).tolist(),
            *obs[55:124].astype(float).tolist(),
            *self.target_q.astype(float).tolist(),
            *cmd_q.astype(float).tolist(),
            *tau_pd.astype(float).tolist(),
            *robot_anchor_quat.astype(float).tolist(),
            *motion_anchor_quat_raw.astype(float).tolist(),
            *motion_anchor_quat_aligned.astype(float).tolist(),
            *anchor_rel_quat.astype(float).tolist(),
        ]
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def run_policy(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_action = self.policy_session.run(None, {self.policy_input_name: obs.reshape(1, -1)})[0].reshape(-1)
        action = self.set_action(raw_action)
        return action, raw_action

    def _sensor_ages_s(self, now: float | None = None) -> dict[str, float | None]:
        now = time.perf_counter() if now is None else now
        ages: dict[str, float | None] = {}
        for name, t in (
            ("leg", self._leg_state_t),
            ("arm", self._arm_state_t),
            ("waist", self._waist_state_t),
            ("imu", self._imu_state_t),
        ):
            ages[name] = None if t is None else now - t
        return ages

    def _trigger_safety_stop(self, reason: str) -> None:
        logging.warning("Safety stop: %s", reason)
        self.e_stop_active = True
        self.state = ControllerState.DAMPING
        self.enter_damping_state()

    def debug_print(self, step: int, obs: np.ndarray, action: np.ndarray, tau: np.ndarray) -> None:
        np.set_printoptions(precision=3, suppress=True, linewidth=160)
        cmd_jp = obs[0:23]
        cmd_jv = obs[23:46]
        anchor6d = obs[46:52]
        bav = obs[52:55]
        jp_rel = obs[55:78]
        jv = obs[78:101]
        last_act = obs[101:124]
        q, qd = self.get_policy_joint_state()
        pelvis_quat, omega = self.get_imu_data()
        torso_quat = self.get_robot_anchor_quat()
        motion_quat_raw = self.motion.anchor_quat_at(self.motion_t).astype(np.float32)
        motion_quat_aligned = self._motion_anchor_quat_aligned()
        anchor_rel_quat = quat_relative(torso_quat, motion_quat_aligned).astype(np.float32)
        pelvis_pos = np.zeros(3, dtype=np.float32)
        pelvis_lin_vel = np.zeros(3, dtype=np.float32)

        ages = self._sensor_ages_s()
        age_str = ", ".join(
            f"{k}={v:.3f}s" if v is not None else f"{k}=n/a" for k, v in ages.items()
        )
        print(f"\n========== step {step}  motion_t={self.motion_t} ==========")
        print(f"sensor age     : {age_str}")
        print(f"pelvis pos     : {pelvis_pos}")
        print(f"pelvis quat    : {pelvis_quat}")
        print(f"pelvis lin vel : {pelvis_lin_vel}")
        print(f"torso quat     : {torso_quat}")
        print(f"pelvis ang vel : {omega}  (body frame)")
        print(f"motion quat    : {motion_quat_raw}")
        print(f"motion quat'   : {motion_quat_aligned}")
        print(f"anchor rel rpy : {np.rad2deg(quat_to_rpy(anchor_rel_quat))} deg")
        print(f"q (Isaac order): {q}")
        print(f"qd(Isaac order): {qd}")
        print("--- obs ---")
        print(f"cmd joint_pos  : {cmd_jp}")
        print(f"cmd joint_vel  : {cmd_jv}")
        print(f"anchor_ori_6d  : {anchor6d}")
        print(f"base_ang_vel_b : {bav}")
        print(f"joint_pos_rel  : {jp_rel}")
        print(f"joint_vel      : {jv}")
        print(f"last_action    : {last_act}")
        print("--- io ---")
        print(f"action (new)   : {action}")
        print(
            f"action |max|   : {np.abs(action).max():.3f}  "
            f"joint={POLICY_JOINT_NAMES[int(np.argmax(np.abs(action)))]}"
        )
        print(f"target_q       : {self.target_q}")
        print(f"torque         : {tau}")
        print(
            f"torque |max|   : {np.abs(tau).max():.2f}  "
            f"joint={POLICY_JOINT_NAMES[int(np.argmax(np.abs(tau)))]}"
        )
        ankle_torque_names = (
            "left_ankle_pitch_joint",
            "right_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
        )
        ankle_torque_str = ", ".join(
            f"{joint_name}={tau[POLICY_JOINT_NAMES.index(joint_name)]:+.3f}"
            for joint_name in ankle_torque_names
        )
        print(f"ankle torque   : {ankle_torque_str}")
        self._print_tracking_diagnostics(cmd_jp, cmd_jv, q, qd)
        self._print_roll_joint_diagnostics(cmd_jp, q, action, tau)

    def _print_tracking_diagnostics(
        self,
        cmd_jp: np.ndarray,
        cmd_jv: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> None:
        pos_err = q - cmd_jp
        vel_err = qd - cmd_jv
        target_err = self.target_q - cmd_jp
        print("--- tracking diag ---")
        for label, values in (
            ("q-cmd", pos_err),
            ("qd-cmd", vel_err),
            ("target-cmd", target_err),
        ):
            top_idx = np.argsort(np.abs(values))[-5:][::-1]
            parts = [
                f"{POLICY_JOINT_NAMES[i]}={values[i]:+.3f}"
                for i in top_idx
            ]
            print(f"{label:10s}: " + ", ".join(parts))

    def _print_roll_joint_diagnostics(
        self,
        cmd_jp: np.ndarray,
        q: np.ndarray,
        action: np.ndarray,
        tau: np.ndarray,
    ) -> None:
        diag_joint_names = (
            "left_hip_roll_joint",
            "right_hip_roll_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
        )
        print("--- roll joint diag ---")
        for joint_name in diag_joint_names:
            idx = POLICY_JOINT_NAMES.index(joint_name)
            print(
                f"{joint_name:24s}: "
                f"cmd={cmd_jp[idx]:+7.3f}  "
                f"q={q[idx]:+7.3f}  "
                f"target={self.target_q[idx]:+7.3f}  "
                f"action={action[idx]:+7.3f}  "
                f"tau={tau[idx]:+7.3f}"
            )

    def policy_targets_to_sdk(self, target_q_policy: np.ndarray):
        leg = self.default_leg.copy()
        arm = self.default_arm.copy()
        waist = self.default_waist.copy()
        head = self.default_head.copy()
        for i, (group, idx) in enumerate(POLICY_TO_SDK):
            val = float(target_q_policy[i])
            if group == "leg":
                leg[idx] = val
            elif group == "arm":
                arm[idx] = val
            elif group == "waist":
                waist[idx] = val
        return leg, arm, waist, head

    def policy_values_to_sdk(
        self,
        policy_values: np.ndarray,
        *,
        leg_fill: float = 0.0,
        arm_fill: float = 0.0,
        waist_fill: float = 0.0,
        head_fill: float = 0.0,
    ):
        leg = np.full(magicbot.LEG_JOINT_NUM, leg_fill, dtype=np.float32)
        arm = np.full(magicbot.ARM_JOINT_NUM, arm_fill, dtype=np.float32)
        waist = np.full(magicbot.WAIST_JOINT_NUM, waist_fill, dtype=np.float32)
        head = np.full(magicbot.HEAD_JOINT_NUM, head_fill, dtype=np.float32)
        for i, (group, idx) in enumerate(POLICY_TO_SDK):
            val = float(policy_values[i])
            if group == "leg":
                leg[idx] = val
            elif group == "arm":
                arm[idx] = val
            elif group == "waist":
                waist[idx] = val
        return leg, arm, waist, head

    # -------------------------------------------------------------- commands ---
    def send_zero_torque_commands(self):
        if self.controller is None:
            return
        for publish, n in (
            (self.controller.publish_leg_command, magicbot.LEG_JOINT_NUM),
            (self.controller.publish_arm_command, magicbot.ARM_JOINT_NUM),
            (self.controller.publish_waist_command, magicbot.WAIST_JOINT_NUM),
            (self.controller.publish_head_command, magicbot.HEAD_JOINT_NUM),
        ):
            cmd = magicbot.JointCommand()
            for _ in range(n):
                j = magicbot.SingleJointCommand()
                j.operation_mode = 200
                cmd.joints.append(j)
            publish(cmd)

    def send_position_commands(
        self,
        leg_pos,
        leg_kp,
        leg_kd,
        ankle_extra_kds,
        arm_pos,
        arm_kp,
        arm_kd,
        waist_pos,
        waist_kp,
        waist_kd,
        head_pos,
    ):
        if self.controller is None:
            return

        leg_cmd = magicbot.JointCommand()
        for i in range(magicbot.LEG_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.leg_mode[i])
            j.pos = float(leg_pos[i])
            j.kp = float(leg_kp[i])
            j.kd = float(leg_kd[i])
            j.vel = 0.0
            j.toq = 0.0
            j.extra_kd = float(ankle_extra_kds[i])
            leg_cmd.joints.append(j)

        arm_cmd = magicbot.JointCommand()
        for i in range(magicbot.ARM_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.arm_mode[i])
            j.pos = float(arm_pos[i])
            j.kp = float(arm_kp[i])
            j.kd = float(arm_kd[i])
            j.vel = 0.0
            j.toq = 0.0
            arm_cmd.joints.append(j)

        waist_cmd = magicbot.JointCommand()
        for i in range(magicbot.WAIST_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.waist_mode[i])
            j.pos = float(waist_pos[i])
            j.kp = float(waist_kp[i])
            j.kd = float(waist_kd[i])
            j.vel = 0.0
            j.toq = 0.0
            waist_cmd.joints.append(j)

        head_cmd = magicbot.JointCommand()
        for i in range(magicbot.HEAD_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.head_mode[i])
            j.pos = float(head_pos[i])
            j.kp = float(self.config.head_kp[i])
            j.kd = float(self.config.head_kd[i])
            j.vel = 0.0
            j.toq = 0.0
            head_cmd.joints.append(j)

        self.controller.publish_leg_command(leg_cmd)
        self.controller.publish_arm_command(arm_cmd)
        self.controller.publish_waist_command(waist_cmd)
        self.controller.publish_head_command(head_cmd)

    def _default_pose_gains(self, gain_scale: float = 1.0):
        ramp_start = self.config.recovery_gain_ramp_start
        ramp_end = self.config.recovery_gain_ramp_end
        alpha = float(gain_scale)
        if self.config.recovery_gain_ramp:
            t = alpha * alpha * (3.0 - 2.0 * alpha)
            s = (ramp_start + (ramp_end - ramp_start) * t) * self.config.recovery_kp_scale
        else:
            s = ramp_end * self.config.recovery_kp_scale

        mode = self.config.default_pose_gain_mode
        if mode == "mimic":
            return (
                self.leg_kp_sdk * s,
                self.leg_kd_sdk * s,
                self.arm_kp_sdk * s,
                self.arm_kd_sdk * s,
                self.waist_kp_sdk * s,
                self.waist_kd_sdk * s,
                self.config.head_kp * s,
                self.config.head_kd * s,
            )
        if mode == "hybrid":
            return (
                self.config.rec_leg_kp * s,
                self.config.rec_leg_kd * s,
                self.arm_kp_sdk * s,
                self.arm_kd_sdk * s,
                self.waist_kp_sdk * s,
                self.waist_kd_sdk * s,
                self.config.head_kp * s,
                self.config.head_kd * s,
            )
        return (
            self.config.rec_leg_kp * s,
            self.config.rec_leg_kd * s,
            self.config.arm_kp * s,
            self.config.arm_kd * s,
            self.config.waist_kp * s,
            self.config.waist_kd * s,
            self.config.head_kp * s,
            self.config.head_kd * s,
        )

    def send_default_pose(self, gain_scale: float = 1.0):
        leg_kp, leg_kd, arm_kp, arm_kd, waist_kp, waist_kd, _, _ = self._default_pose_gains(gain_scale)
        self.send_position_commands(
            self.default_leg,
            leg_kp,
            leg_kd,
            self.zero_extra_kds,
            self.default_arm,
            arm_kp,
            arm_kd,
            self.default_waist,
            waist_kp,
            waist_kd,
            self.default_head,
        )

    def send_active_targets(self):
        q, qd = self.get_policy_joint_state()
        cmd_q = self.command_q_from_pd(q, qd)
        leg, arm, waist, head = self.policy_targets_to_sdk(cmd_q)
        self.send_position_commands(
            leg,
            self.leg_kp_sdk,
            self.leg_kd_sdk,
            self.config.extra_kds,
            arm,
            self.arm_kp_sdk,
            self.arm_kd_sdk,
            waist,
            self.waist_kp_sdk,
            self.waist_kd_sdk,
            head,
        )

    def send_active_torques(self):
        q, qd = self.get_policy_joint_state()
        tau = self.compute_pd_torque(q, qd)
        leg_tau, arm_tau, waist_tau, _ = self.policy_values_to_sdk(tau)

        leg_pos, leg_vel = self._read_group_arrays(self.leg_joint_state, magicbot.LEG_JOINT_NUM)
        arm_pos, arm_vel = self._read_group_arrays(self.arm_joint_state, magicbot.ARM_JOINT_NUM)
        waist_pos, waist_vel = self._read_group_arrays(self.waist_joint_state, magicbot.WAIST_JOINT_NUM)
        head_pos, head_vel = self._read_group_arrays(self.head_joint_state, magicbot.HEAD_JOINT_NUM)
        del leg_vel, arm_vel, waist_vel, head_vel

        zero_leg = np.zeros(magicbot.LEG_JOINT_NUM, dtype=np.float32)
        zero_arm = np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)
        zero_waist = np.zeros(magicbot.WAIST_JOINT_NUM, dtype=np.float32)
        zero_head = np.zeros(magicbot.HEAD_JOINT_NUM, dtype=np.float32)

        if self.controller is None:
            return

        leg_cmd = magicbot.JointCommand()
        for i in range(magicbot.LEG_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.leg_mode[i])
            j.pos = float(leg_pos[i])
            j.kp = float(zero_leg[i])
            j.kd = float(zero_leg[i])
            j.vel = 0.0
            j.toq = float(leg_tau[i])
            j.extra_kd = 0.0
            leg_cmd.joints.append(j)

        arm_cmd = magicbot.JointCommand()
        for i in range(magicbot.ARM_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.arm_mode[i])
            j.pos = float(arm_pos[i])
            j.kp = float(zero_arm[i])
            j.kd = float(zero_arm[i])
            j.vel = 0.0
            j.toq = float(arm_tau[i])
            arm_cmd.joints.append(j)

        waist_cmd = magicbot.JointCommand()
        for i in range(magicbot.WAIST_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.waist_mode[i])
            j.pos = float(waist_pos[i])
            j.kp = float(zero_waist[i])
            j.kd = float(zero_waist[i])
            j.vel = 0.0
            j.toq = float(waist_tau[i])
            waist_cmd.joints.append(j)

        head_cmd = magicbot.JointCommand()
        for i in range(magicbot.HEAD_JOINT_NUM):
            j = magicbot.SingleJointCommand()
            j.operation_mode = int(self.config.head_mode[i])
            j.pos = float(head_pos[i])
            j.kp = float(zero_head[i])
            j.kd = float(zero_head[i])
            j.vel = 0.0
            j.toq = 0.0
            head_cmd.joints.append(j)

        self.controller.publish_leg_command(leg_cmd)
        self.controller.publish_arm_command(arm_cmd)
        self.controller.publish_waist_command(waist_cmd)
        self.controller.publish_head_command(head_cmd)

    # ----------------------------------------------------------- state machine
    def joystick_loop(self):
        while self.joystick_running and running:
            try:
                _, _, e_stop, btn = self.gamepad.get_command()
                self.cmd_btn = btn
                if e_stop:
                    logging.info("Emergency stop from gamepad")
                    self.e_stop_active = True
                    break
                time.sleep(0.01)
            except Exception as exc:
                logging.error("Joystick error: %s", exc)
                time.sleep(0.1)

    def start_joystick_thread(self):
        self.joystick_thread = threading.Thread(target=self.joystick_loop, daemon=True)
        self.joystick_thread.start()

    def zero_torque_state(self):
        logging.info("Zero torque — press A to move to default pose")
        self.state = ControllerState.ZERO_TORQUE
        while not self.cmd_btn[0] and running and not self.e_stop_active:
            self.send_zero_torque_commands()
            time.sleep(self.config.control_dt)

    def move_to_default_pos(self):
        self.state = ControllerState.MOVE_TO_DEFAULT
        num_step = int(self.config.interp_duration / self.config.control_dt)
        self.init_dof_pos_leg, _ = self._read_group_arrays(self.leg_joint_state, magicbot.LEG_JOINT_NUM)
        self.init_dof_pos_arm, _ = self._read_group_arrays(self.arm_joint_state, magicbot.ARM_JOINT_NUM)
        self.init_dof_pos_waist, _ = self._read_group_arrays(self.waist_joint_state, magicbot.WAIST_JOINT_NUM)
        self.init_dof_pos_head, _ = self._read_group_arrays(self.head_joint_state, magicbot.HEAD_JOINT_NUM)

        target_leg = self.default_leg.copy()
        target_arm = self.default_arm.copy()
        target_waist = self.default_waist.copy()
        target_head = self.default_head.copy()

        logging.info(
            "Interp start leg=%s arm=%s waist=%s",
            np.array2string(self.init_dof_pos_leg, precision=2, separator=", "),
            np.array2string(self.init_dof_pos_arm, precision=2, separator=", "),
            np.array2string(self.init_dof_pos_waist, precision=2, separator=", "),
        )
        yaw0 = yaw_from_quat(self.motion.pelvis_quat_at(0))
        logging.info("Inherited motion[0] pelvis yaw = %+.2f deg", np.rad2deg(yaw0))

        interval = self.config.control_dt
        next_t = time.perf_counter() + interval
        for step in range(num_step + 1):
            if self.e_stop_active:
                return
            alpha = step / max(num_step, 1)
            leg = self.init_dof_pos_leg * (1 - alpha) + target_leg * alpha
            arm = self.init_dof_pos_arm * (1 - alpha) + target_arm * alpha
            waist = self.init_dof_pos_waist * (1 - alpha) + target_waist * alpha
            head = self.init_dof_pos_head * (1 - alpha) + target_head * alpha
            leg_kp, leg_kd, arm_kp, arm_kd, waist_kp, waist_kd, _, _ = self._default_pose_gains(alpha)
            self.send_position_commands(
                leg,
                leg_kp,
                leg_kd,
                self.zero_extra_kds,
                arm,
                arm_kp,
                arm_kd,
                waist,
                waist_kp,
                waist_kd,
                head,
            )
            next_t += interval
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)

    def default_pos_state(self):
        logging.info("Default pose — press B to start mimic")
        self.state = ControllerState.DEFAULT_POSITION
        interval = self.config.control_dt
        next_t = time.perf_counter() + interval
        while not self.cmd_btn[1] and running and not self.e_stop_active:
            self.send_default_pose()
            next_t += interval
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
        if running and not self.e_stop_active:
            self.state = ControllerState.ACTIVE_CONTROL
            self.last_action[:] = 0.0
            self.target_q = self.default_q.copy()
            self.motion_t = 0
            self.motion_world_align_quat = quat_relative(
                self.motion.anchor_quat_at(0).astype(np.float32),
                self.get_robot_anchor_quat().astype(np.float32),
            ).astype(np.float32)
            # Run policy immediately on the first ACTIVE_CONTROL tick, then at fixed policy_dt.
            self.policy_step = 0
            self.next_policy_leg_seq = self._leg_state_seq
            logging.info(
                "Safety: action_clip=%s hip_roll_action_clip=%s torque_clip=%s",
                self.config.action_clip,
                self.config.hip_roll_action_clip,
                self.config.torque_clip,
            )
            logging.info("Aligned motion[0] anchor to current robot anchor for ACTIVE_CONTROL start")

    def run_active_control(self):
        if self.e_stop_active:
            return
        self.counter += 1
        if self.next_policy_leg_seq is None:
            self.next_policy_leg_seq = self._leg_state_seq
        if self._leg_state_seq >= self.next_policy_leg_seq:
            obs = self.build_obs()
            action, raw_action = self.run_policy(obs)
            policy_step = self.policy_step
            q, qd = self.get_policy_joint_state()
            self.log_obs55_csv(policy_step, obs, q, qd)
            self.log_policy_io(policy_step, obs, raw_action)
            if policy_step < self.config.debug_steps:
                tau = self.compute_pd_torque(q, qd)
                self.debug_print(policy_step, obs, action, tau)
            self.motion_t = (self.motion_t + self.motion_steps_per_policy) % self.motion.T
            self.policy_step += 1
            self.next_policy_leg_seq += self.config.control_decimation
            if self._leg_state_seq - self.next_policy_leg_seq >= self.config.control_decimation:
                self.next_policy_leg_seq = self._leg_state_seq + self.config.control_decimation
        if not self.e_stop_active:
            self.send_active_targets()

    def enter_damping_state(self):
        self.state = ControllerState.DAMPING
        self.send_zero_torque_commands()

    def shutdown(self):
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        if self.robot:
            self.enter_damping_state()
            self.robot.disconnect()
            self.robot.shutdown()


def main():
    global running
    setup_project_logging()
    signal.signal(signal.SIGINT, signal_handler)

    parser = argparse.ArgumentParser(description="Deploy Z1 mimic policy on real robot")
    parser.add_argument("--config", type=str, default="z1_mimic_23dof.yaml")
    parser.add_argument(
        "--debug_steps",
        type=int,
        default=None,
        help="Print full obs/action/tau for the first N policy steps (overrides config).",
    )
    args = parser.parse_args()

    config_path = os.path.join("configs", args.config)
    config = Config(config_path)
    if args.debug_steps is not None:
        config.debug_steps = args.debug_steps
    controller = MimicZ1Controller(config)
    if not controller.robot:
        return -1

    try:
        controller.start_joystick_thread()
        controller.zero_torque_state()
        if controller.e_stop_active:
            return 0

        controller.move_to_default_pos()
        if controller.e_stop_active:
            return 0

        controller.default_pos_state()
        if controller.e_stop_active:
            return 0

        logging.info("Active mimic control — press Y to stop")
        interval = config.control_dt
        next_t = time.perf_counter() + interval
        while (
            running
            and controller.state == ControllerState.ACTIVE_CONTROL
            and not controller.e_stop_active
        ):
            controller.run_active_control()
            if controller.cmd_btn[3]:
                logging.info("Stop button pressed")
                break
            next_t += interval
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)

        controller.move_to_default_pos()
        controller.default_pos_state()
    except KeyboardInterrupt:
        logging.info("Keyboard interrupt")
    except Exception as exc:
        logging.error("Control loop error: %s", exc)
    finally:
        controller.shutdown()
        logging.info("Exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
