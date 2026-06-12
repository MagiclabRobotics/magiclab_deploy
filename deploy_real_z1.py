from typing import Union
import numpy as np
import time
import torch
import logging
import signal
import sys
from scipy.spatial.transform import Rotation as R
from enum import Enum

import magicbot_z1_python as magicbot
import gamepad_reader_btp
import threading

from config_z1 import Config

import onnxruntime as ort
import os
import select
import termios
import tty

np.set_printoptions(precision=2, suppress=True, floatmode='fixed')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Global variables
robot = None
running = True

# State enumeration
class ControllerState(Enum):
    ZERO_TORQUE = 0
    MOVE_TO_DEFAULT = 1
    DEFAULT_POSITION = 2
    ACTIVE_CONTROL = 3
    DAMPING = 4

def signal_handler(signum, frame):
    """Signal handler for graceful exit"""
    global robot, running
    running = False
    logging.info("Received interrupt signal (%s), exiting...", signum)

    if robot:
        robot.stop_input_device()
        # Send damping command for safe stop
        robot.enter_damping_state()
        robot.disconnect()
        logging.info("Robot disconnected")
        robot.shutdown()
        logging.info("Robot shutdown")
    sys.exit(0)

def get_gravity_orientation(quaternion):
    """Calculate gravity direction from quaternion"""
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)
    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation

def update_hist(hist_buf, cur, dim):
    # Remove oldest frame, add latest frame
    cur = cur.to(hist_buf.device)
    res = torch.cat([hist_buf[:, dim:], cur], dim=-1)
    return res


def wrap_range(target, min_v, max_v):
    """Clamp target into [min_v, max_v]."""
    if min_v > max_v:
        raise ValueError(f"Invalid range: min({min_v}) > max({max_v})")
    return min(max(target, min_v), max_v)


class SSHKeyboardController:
    """Read single-key commands from the current terminal in cbreak mode."""

    def __init__(self, vel_scale):
        self.vel_scale = np.array(vel_scale, dtype=np.float32)
        self.cmd = np.zeros(3, dtype=np.float32)
        self.btn = [False, False, False, False]
        self.e_stop = False
        self._fd = None
        self._old_settings = None
        self.enabled = sys.stdin.isatty()

    def start(self):
        if not self.enabled:
            return False
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        logging.info(
            "SSH keyboard control enabled: WASD move, Q/E yaw, J=start(A), K=active(B), X=stop(Y), SPACE=e-stop, Z=reset cmd"
        )
        return True

    def stop(self):
        if self._fd is not None and self._old_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
        self._fd = None
        self._old_settings = None

    def poll(self):
        if not self.enabled or self._fd is None:
            return self.cmd.copy(), 0.0, self.e_stop, tuple(self.btn)

        pressed = False
        while True:
            readable, _, _ = select.select([sys.stdin], [], [], 0.0)
            if not readable:
                break
            ch = sys.stdin.read(1)
            if not ch:
                break
            pressed = True
            key = ch.lower()
            if key == "w":
                self.cmd[0] = self.vel_scale[0]
            elif key == "s":
                self.cmd[0] = -self.vel_scale[0]
            elif key == "a":
                self.cmd[1] = self.vel_scale[1]
            elif key == "d":
                self.cmd[1] = -self.vel_scale[1]
            elif key == "q":
                self.cmd[2] = self.vel_scale[2]
            elif key == "e":
                self.cmd[2] = -self.vel_scale[2]
            elif key == "z":
                self.cmd[:] = 0.0
            elif key == "j":
                self.btn[0] = True
            elif key == "k":
                self.btn[1] = True
            elif key == "u":
                self.btn[2] = True
            elif key == "x":
                self.btn[3] = True
            elif ch == " ":
                self.e_stop = True

        lin_speed = np.array([self.cmd[0], self.cmd[1]], dtype=np.float32)
        ang_speed = float(self.cmd[2])
        btn = tuple(self.btn)
        if pressed:
            self.btn = [False, False, False, False]
        return lin_speed, ang_speed, self.e_stop, btn

class MagicBotController:
    def __init__(self, config):
        self.config = config
        self.robot = None
        self.controller = None
        self.state = ControllerState.ZERO_TORQUE

        # Initialize ONNX policy network
        if not os.path.exists(config.policy_path):
            raise FileNotFoundError(f"Policy file not found: {config.policy_path}")

        self.policy_session = ort.InferenceSession(config.policy_path, providers=['CPUExecutionProvider'])
        logging.info("Policy ONNX model loaded successfully")
        self.policy_inference = lambda inputs: self.policy_session.run(
            None, {self.policy_session.get_inputs()[0].name: inputs[0]}
        )

        # Initialize ONNX odom network
        if not os.path.exists(config.odom_path):
            raise FileNotFoundError(f"Odom file not found: {config.odom_path}")

        self.odom_session = ort.InferenceSession(config.odom_path, providers=['CPUExecutionProvider'])
        logging.info("Odom ONNX model loaded successfully")
        self.odom_inference = lambda inputs: self.odom_session.run(
            None, {self.odom_session.get_inputs()[0].name: inputs[0]}
        )

        # Initialize state variables
        self.num_actions = self.config.num_actions
        self.num_obs = self.config.num_obs
        self.num_odom_obs = self.config.num_odom_obs
        self.num_odom_output = self.config.num_odom_output
        self.his_obs = self.config.his_obs
        self.his_odom_obs = self.config.his_odom_obs
        self.observation_use_gait_phase = self.config.observation_use_gait_phase

        # Calculate policy observation
        self.policy_obs_dim = self.num_obs + (2 if self.observation_use_gait_phase else 0)

        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.target_dof_pos = self.config.default_leg_angles.copy()

        # History buffers (flattened), numpy format, for ONNX inference
        self.history_obs = np.zeros(
            (1, self.policy_obs_dim * self.his_obs), dtype=np.float32
        )
        self.history_odom = np.zeros(
            (1, self.num_odom_obs * self.his_odom_obs), dtype=np.float32
        )

        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self.cmd = np.array(self.config.cmd_init, dtype=np.float32)
        self.cmd_raw = np.array(self.config.cmd_init, dtype=np.float32)
        self.cmd_adjusted_prev = np.array(self.config.cmd_init, dtype=np.float32)
        self.actual_base_vel = np.zeros(3, dtype=np.float32)
        self.odom_vel_raw = np.zeros(3, dtype=np.float32)
        self.imu_yaw_rate = 0.0
        self.cmd_btn = (False, False, False, False)
        self.e_stop_active = False
        self.control_dt = self.config.control_dt
        self.cycle_time = self.config.cycle_time

        self.counter = 0
        self.common_iter = 0
        self.start_walking = False
        self.last_gait_cos = 1.0
        self.first_frame = True
        # Gait-cycle counter, previously used to print ankle torques only for the first few cycles.
        self.last_cycle_index = 0

        # cmd regulation state
        self.cmd_des_final_old = np.array(self.config.cmd_init, dtype=np.float32)

        self.keyboard = SSHKeyboardController(config.controller_scale)
        self.use_keyboard = self.keyboard.start()
        self.gamepad = None
        if self.use_keyboard:
            self.joystick_command = self.keyboard.poll
        else:
            self.gamepad = gamepad_reader_btp.Gamepad(
                vel_scale_x=config.controller_scale[0],
                vel_scale_y=config.controller_scale[1],
                vel_scale_rot=config.controller_scale[2],
            )
            self.joystick_command = self.gamepad.get_command
        self.running = True
        self.interp_initialized = False

        # Joystick thread variables
        self.joystick_thread = None
        self.joystick_running = True

        # Joint state cache
        self.leg_joint_state = None
        self.arm_joint_state = None
        self.waist_joint_state = None
        self.head_joint_state = None
        self.body_imu_data = None
        self.wireless_remote_data = None

        self.active_transition_steps = max(1, int(0.5 / self.control_dt))
        self.active_transition_counter = 0

        # Initialize robot connection
        self.initialize_robot()

    def reset_control_state_for_default_pose(self):
        """Clear latched policy/controller state before holding or leaving default pose."""
        self.action.fill(0.0)
        self.target_dof_pos = self.config.default_leg_angles.copy()
        self.history_obs.fill(0.0)
        self.history_odom.fill(0.0)
        self.obs.fill(0.0)
        self.counter = 0
        self.common_iter = 0
        self.start_walking = False
        self.last_gait_cos = 1.0
        self.first_frame = True
        self.last_cycle_index = 0
        self.cmd = np.array(self.config.cmd_init, dtype=np.float32)
        self.cmd_raw = np.array(self.config.cmd_init, dtype=np.float32)
        self.cmd_adjusted_prev = np.array(self.config.cmd_init, dtype=np.float32)
        self.cmd_des_final_old = np.array(self.config.cmd_init, dtype=np.float32)
        self.actual_base_vel.fill(0.0)
        self.odom_vel_raw.fill(0.0)
        self.imu_yaw_rate = 0.0
        self.active_transition_counter = 0

    def _compute_gait_phase(self, phase, cmd, start_walking, last_gait_cos):
        """gait phase logic"""
        gait = np.sin(2 * np.pi * phase)
        gait_sin = np.sin(2 * np.pi * phase)
        gait_cos = np.cos(2 * np.pi * phase)
        no_cmd = (
            abs(cmd[0]) < 0.02
            and abs(cmd[1]) < 0.02
            and abs(cmd[2]) < 0.02
        )

        if no_cmd:
            if (-0.05 <= gait <= 0.05) and last_gait_cos >= 0.95 and start_walking:
                start_walking = False

            if not start_walking:
                gait_sin = 1.0
                gait_cos = 1.0
            else:
                gait_sin = np.sin(2 * np.pi * phase)
                gait_cos = np.cos(2 * np.pi * phase)
        else:
            start_walking = True
            gait_sin = np.sin(2 * np.pi * phase)
            gait_cos = np.cos(2 * np.pi * phase)

        last_gait_cos = gait_cos
        return gait_sin, gait_cos, start_walking, last_gait_cos

    def apply_vel_acc_limit(self, curr_vel, curr_vel_old, vel_lim_min, vel_lim_max, acc_lim_min, acc_lim_max, dt):
        """Apply velocity and acceleration limits"""
        min_vel_acc_limited = curr_vel_old + acc_lim_min * dt
        max_vel_acc_limited = curr_vel_old + acc_lim_max * dt

        result_vel = np.zeros(3, dtype=np.float32)
        for i in range(3):
            result_vel[i] = wrap_range(curr_vel[i], min_vel_acc_limited[i], max_vel_acc_limited[i])
            result_vel[i] = wrap_range(result_vel[i], vel_lim_min[i], vel_lim_max[i])
        return result_vel

    def get_xy_yaw_scale_for_ctrl(self, xy_yaw_cur, xy_yaw_vel_max, xy_yaw_vel_min, xy_yaw_scale, priority, weight):
        """Get XY/Yaw scale for control"""
        priority_vector = [int(priority[i]) for i in range(3)]

        for p in range(3):
            order_p = priority_vector.index(p)
            for j in range(p + 1, 3):
                order_j = priority_vector.index(j)
                if xy_yaw_cur[order_p] >= 0.0:
                    ratio = abs(xy_yaw_cur[order_p] / max(xy_yaw_vel_max[order_p], 1e-6))
                else:
                    ratio = abs(xy_yaw_cur[order_p] / min(xy_yaw_vel_min[order_p], -1e-6))
                xy_yaw_scale[order_j] *= ratio * (-weight[order_p]) + 1.0

        for i in range(3):
            xy_yaw_scale[i] = max(xy_yaw_scale[i], 0.0)

    def adjust_command_priority(self, cmd_des):
        """Adjust command priority"""
        xy_yaw_cur = cmd_des.astype(np.float32).copy()
        xy_yaw_vel_max = self.config.xy_yaw_vel_max
        xy_yaw_vel_min = self.config.xy_yaw_vel_min
        xy_yaw_scale = np.ones(3, dtype=np.float32)
        xy_yaw_priority = self.config.xy_yaw_priority
        xy_yaw_weight = self.config.xy_yaw_weight

        self.get_xy_yaw_scale_for_ctrl(
            xy_yaw_cur,
            xy_yaw_vel_max,
            xy_yaw_vel_min,
            xy_yaw_scale,
            xy_yaw_priority,
            xy_yaw_weight,
        )

        cmd_des_regulate = cmd_des * xy_yaw_scale
        cmd_des_final = self.apply_vel_acc_limit(
            cmd_des_regulate,
            self.cmd_des_final_old,
            self.config.xy_yaw_vel_min,
            self.config.xy_yaw_vel_max,
            self.config.xy_yaw_acc_min,
            self.config.xy_yaw_acc_max,
            self.control_dt,
        )
        self.cmd_des_final_old = cmd_des_final.copy()
        return cmd_des_final

    def initialize_robot(self):
        """Initialize robot connection"""
        global robot
        try:
            self.robot = magicbot.MagicRobot()
            robot = self.robot
            
            # Configure local IP address
            local_ip = "192.168.54.111"  # Adjust according to actual network configuration
            if not self.robot.initialize(local_ip):
                logging.error("Failed to initialize robot SDK")
                return False

            # Connect to robot
            status = self.robot.connect()
            if status.code != magicbot.ErrorCode.OK:
                logging.error("Failed to connect to robot: %s", status.message)
                return False

            logging.info("Successfully connected to robot")

            # Switch to low-level controller
            status = self.robot.set_motion_control_level(magicbot.ControllerLevel.LowLevel)
            if status.code != magicbot.ErrorCode.OK:
                logging.error("Failed to switch to low-level controller: %s", status.message)
                return False

            logging.info("Switched to low-level motion controller")

            # Get low-level motion controller
            self.controller = self.robot.get_low_level_motion_controller()

            # Subscribe to sensor data
            self.controller.subscribe_body_imu(self.body_imu_callback)
            logging.info("Subscribed to body IMU data")
            self.controller.subscribe_leg_state(self.leg_state_callback)
            logging.info("Subscribed to leg joint state")
            self.controller.subscribe_arm_state(self.arm_state_callback)
            logging.info("Subscribed to arm joint state")
            self.controller.subscribe_waist_state(self.waist_state_callback)
            logging.info("Subscribed to waist joint state")
            self.controller.subscribe_head_state(self.head_state_callback)
            logging.info("Subscribed to head joint state")

            # Add joystick reading thread
            self.joystick_thread = None
            self.joystick_running = True  
            logging.info("Subscribed to wireless remote data") 
            
            # Wait for sensor data
            self.wait_for_sensor_data()
            
            logging.info("Subscribed to all sensor data")
            self.init_dof_pos_leg = np.zeros(magicbot.LEG_JOINT_NUM, dtype=np.float32)
            self.init_dof_pos_arm = np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)
            self.init_dof_pos_waist = np.zeros(magicbot.WAIST_JOINT_NUM, dtype=np.float32)
            self.init_dof_pos_head = np.zeros(magicbot.HEAD_JOINT_NUM, dtype=np.float32)
            logging.info(f"nums: leg {int(magicbot.LEG_JOINT_NUM)}, arm {int(magicbot.ARM_JOINT_NUM)}, waist {int(magicbot.WAIST_JOINT_NUM)}, head {int(magicbot.HEAD_JOINT_NUM)}")
            return True

        except Exception as e:
            logging.error("Error initializing robot: %s", e)
            return False

    def wait_for_sensor_data(self):
        """Wait for sensor data reception"""
        logging.info("Waiting for sensor data...")
        while self.leg_joint_state is None or self.body_imu_data is None:
            time.sleep(self.control_dt * 10)
        logging.info("Successfully received sensor data")

    def body_imu_callback(self, imu_data):
        """IMU data callback"""
        self.body_imu_data = imu_data

    def leg_state_callback(self, joint_state):
        """Leg joint state callback"""
        self.leg_joint_state = joint_state

    def arm_state_callback(self, joint_state):
        """Arm joint state callback"""
        self.arm_joint_state = joint_state

    def waist_state_callback(self, joint_state):
        """Waist joint state callback"""
        self.waist_joint_state = joint_state

    def head_state_callback(self, joint_state):
        """Head joint state callback"""
        self.head_joint_state = joint_state

    def get_joint_positions(self):
        """Get position information from joint state"""
        if self.leg_joint_state is None:
            return np.zeros(self.num_actions, dtype=np.float32)

        try:
            if not hasattr(self.leg_joint_state, "joints") or self.leg_joint_state.joints is None:
                return np.zeros(self.num_actions, dtype=np.float32)
        except AttributeError:
            return np.zeros(self.num_actions, dtype=np.float32)

        qj = np.zeros(self.num_actions, dtype=np.float32)
        try:
            for i in range(min(self.num_actions, magicbot.LEG_JOINT_NUM)):
                if i < len(self.leg_joint_state.joints):
                    qj[i] = self.leg_joint_state.joints[i].posL
        except (AttributeError, TypeError, IndexError):
            return np.zeros(self.num_actions, dtype=np.float32)

        return qj

    def get_joint_velocities(self):
        """Get velocity information from joint state"""
        if self.leg_joint_state is None:
            return np.zeros(self.num_actions, dtype=np.float32)

        try:
            if not hasattr(self.leg_joint_state, "joints") or self.leg_joint_state.joints is None:
                return np.zeros(self.num_actions, dtype=np.float32)
        except AttributeError:
            return np.zeros(self.num_actions, dtype=np.float32)

        dqj = np.zeros(self.num_actions, dtype=np.float32)
        try:
            for i in range(min(self.num_actions, magicbot.LEG_JOINT_NUM)):
                if i < len(self.leg_joint_state.joints):
                    dqj[i] = self.leg_joint_state.joints[i].vel
        except (AttributeError, TypeError, IndexError):
            return np.zeros(self.num_actions, dtype=np.float32)

        return dqj

    def get_arm_positions(self):
        """Get arm joint positions"""
        if self.arm_joint_state is None:
            return np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)

        try:
            if not hasattr(self.arm_joint_state, "joints") or self.arm_joint_state.joints is None:
                return np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)
        except AttributeError:
            return np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)

        arm_pos = np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)
        try:
            for i in range(magicbot.ARM_JOINT_NUM):
                if i < len(self.arm_joint_state.joints):
                    arm_pos[i] = self.arm_joint_state.joints[i].posL
        except (AttributeError, TypeError, IndexError):
            return np.zeros(magicbot.ARM_JOINT_NUM, dtype=np.float32)

        return arm_pos

    def get_imu_data(self):
        """Get orientation and angular velocity from IMU data"""
        ori_ori = list(self.body_imu_data.orientation)
        orientation = np.array(ori_ori, dtype=np.float32)
        angular_velocity = np.array(self.body_imu_data.angular_velocity, dtype=float)

        return orientation, angular_velocity

    def joystick_loop(self):
        """Joystick reading loop"""

        loop_count = 0
        while self.joystick_running and self.running:
            try:
                loop_count += 1
                lin_speed, ang_speed, e_stop, btn = self.joystick_command()
                if e_stop:
                    logging.info("Emergency stop triggered from gamepad")
                    self.e_stop_active = True
                    self.running = False
                    break

                # Update command (with priority/vel/acc regulation)
                cmd_des = np.array([lin_speed[0], lin_speed[1], ang_speed], dtype=np.float32)
                self.cmd_raw = cmd_des.copy()
                self.cmd_adjusted_prev = self.cmd.copy()
                self.cmd = self.adjust_command_priority(cmd_des)
                self.cmd_btn = btn
                # Control reading frequency
                time.sleep(0.01)  # 100Hz

            except Exception as e:
                logging.error("Error in joystick loop: %s", e)
                time.sleep(0.1)

    def stop_input_device(self):
        if self.use_keyboard:
            self.keyboard.stop()

    def send_zero_torque_commands(self):
        """Send zero torque commands"""
        if self.controller is None:
            return

        try:
            # Create zero torque commands for all joints
            leg_command = magicbot.JointCommand()
            arm_command = magicbot.JointCommand()
            waist_command = magicbot.JointCommand()
            head_command = magicbot.JointCommand()

            # Set zero torque mode
            for i in range(magicbot.LEG_JOINT_NUM):
                joint = magicbot.SingleJointCommand()
                joint.operation_mode = 200  # Zero torque mode
                joint.pos = 0.0
                joint.vel = 0.0
                joint.toq = 0.0
                joint.kp = 0.0
                joint.kd = 0.0
                joint.extra_kd = 0.0
                leg_command.joints.append(joint)

            for i in range(magicbot.ARM_JOINT_NUM):
                joint = magicbot.SingleJointCommand()
                joint.operation_mode = 200  # Zero torque mode
                joint.pos = 0.0
                joint.vel = 0.0
                joint.toq = 0.0
                joint.kp = 0.0
                joint.kd = 0.0
                arm_command.joints.append(joint)

            for i in range(magicbot.WAIST_JOINT_NUM):
                joint = magicbot.SingleJointCommand()
                joint.operation_mode = 200  # Zero torque mode
                joint.pos = 0.0
                joint.vel = 0.0
                joint.toq = 0.0
                joint.kp = 0.0
                joint.kd = 0.0
                waist_command.joints.append(joint)

            for i in range(magicbot.HEAD_JOINT_NUM):
                joint = magicbot.SingleJointCommand()
                joint.operation_mode = 200  # Zero torque mode
                joint.pos = 0.0
                joint.vel = 0.0
                joint.toq = 0.0
                joint.kp = 0.0
                joint.kd = 0.0
                head_command.joints.append(joint)

            # Publish commands
            self.controller.publish_leg_command(leg_command)
            self.controller.publish_arm_command(arm_command)
            self.controller.publish_waist_command(waist_command)
            self.controller.publish_head_command(head_command)

        except Exception as e:
            logging.error("Error sending zero torque commands: %s", e)

    def send_position_commands(
        self,
        leg_target_positions,
        leg_params,
        arm_target_positions,
        waist_target_positions,
        head_target_positions,
        leg_extra_kd=None,
        arm_params=None,
        waist_params=None,
        head_params=None,
    ):
        """Send position control commands"""
        if self.controller is None:
            return

        try:
            # Split
            leg_num   = magicbot.LEG_JOINT_NUM
            arm_num   = magicbot.ARM_JOINT_NUM
            waist_num = magicbot.WAIST_JOINT_NUM
            head_num  = magicbot.HEAD_JOINT_NUM

            leg_pos   = leg_target_positions
            arm_pos   = arm_target_positions
            waist_pos = waist_target_positions
            head_pos  = head_target_positions

            if leg_extra_kd is None:
                leg_extra_kd = np.zeros(leg_num, dtype=np.float32)
            else:
                leg_extra_kd = np.asarray(leg_extra_kd, dtype=np.float32)

            if arm_params is None:
                arm_params = (self.config.arm_kp, self.config.arm_kd)
            if waist_params is None:
                waist_params = (self.config.waist_kp, self.config.waist_kd)
            if head_params is None:
                head_params = (self.config.head_kp, self.config.head_kd)

            # ---- leg ----
            leg_cmd = magicbot.JointCommand()
            for i in range(leg_num):
                j = magicbot.SingleJointCommand()
                j.operation_mode = int(self.config.leg_mode[i])
                j.pos = float(leg_pos[i])
                j.kp  = float(leg_params[0][i])
                j.kd  = float(leg_params[1][i])
                j.vel = 0.0
                j.toq = 0.0
                j.extra_kd = float(leg_extra_kd[i])
                leg_cmd.joints.append(j)

            # ---- arm ----
            arm_cmd = magicbot.JointCommand()
            for i in range(arm_num):
                j = magicbot.SingleJointCommand()
                j.operation_mode = int(self.config.arm_mode[i])
                j.pos = float(arm_pos[i])
                j.kp  = float(arm_params[0][i])
                j.kd  = float(arm_params[1][i])
                j.vel = 0.0
                j.toq = 0.0
                arm_cmd.joints.append(j)

            # ---- waist ----
            waist_cmd = magicbot.JointCommand()
            for i in range(waist_num):
                j = magicbot.SingleJointCommand()
                j.operation_mode = int(self.config.waist_mode[i])
                j.pos = float(waist_pos[i])
                j.kp  = float(waist_params[0][i])
                j.kd  = float(waist_params[1][i])
                j.vel = 0.0
                j.toq = 0.0
                waist_cmd.joints.append(j)

            # ---- head ----
            head_cmd = magicbot.JointCommand()
            for i in range(head_num):
                j = magicbot.SingleJointCommand()
                j.operation_mode = int(self.config.head_mode[i])
                j.pos = float(head_pos[i])
                j.kp  = float(head_params[0][i])
                j.kd  = float(head_params[1][i])
                j.vel = 0.0
                j.toq = 0.0
                head_cmd.joints.append(j)

            # ---- publish ----
            self.controller.publish_leg_command(leg_cmd)
            self.controller.publish_arm_command(arm_cmd)
            self.controller.publish_waist_command(waist_cmd)
            self.controller.publish_head_command(head_cmd)

        except Exception as e:
            logging.error("Error sending position commands: %s", e)

    def _default_pose_gains(self, gain_scale: float = 1.0):
        alpha = float(np.clip(gain_scale, 0.0, 1.0))
        if self.config.recovery_gain_ramp:
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            gain = (
                self.config.recovery_gain_ramp_start
                + (self.config.recovery_gain_ramp_end - self.config.recovery_gain_ramp_start) * smooth
            )
        else:
            gain = self.config.recovery_gain_ramp_end
        gain *= self.config.recovery_kp_scale

        leg_kp = self.config.rec_leg_kp * gain
        leg_kd = self.config.rec_leg_kd * gain
        arm_kp = self.config.arm_kp * gain
        arm_kd = self.config.arm_kd * gain
        waist_kp = self.config.waist_kp * gain
        waist_kd = self.config.waist_kd * gain
        head_kp = self.config.head_kp * gain
        head_kd = self.config.head_kd * gain
        return leg_kp, leg_kd, arm_kp, arm_kd, waist_kp, waist_kd, head_kp, head_kd

    def send_default_pose(self, gain_scale: float = 1.0):
        leg_kp, leg_kd, arm_kp, arm_kd, waist_kp, waist_kd, head_kp, head_kd = self._default_pose_gains(gain_scale)
        self.send_position_commands(
            self.config.default_leg_angles,
            [leg_kp, leg_kd],
            self.config.default_arm_angles,
            self.config.default_waist_angles,
            self.config.default_head_angles,
            np.zeros(magicbot.LEG_JOINT_NUM, dtype=np.float32),
            [arm_kp, arm_kd],
            [waist_kp, waist_kd],
            [head_kp, head_kd],
        )

    def enter_damping_state(self):
        """Enter damping state (safe stop)"""
        logging.info("Entering damping state")
        self.state = ControllerState.DAMPING
        self.send_zero_torque_commands()

    def zero_torque_state(self):
        """Zero torque state, waiting for start signal"""
        logging.info("Enter zero torque state.")
        logging.info("Waiting for the start signal...")

        self.state = ControllerState.ZERO_TORQUE

        while (
            (self.cmd_btn[0] == False and running and self.state == ControllerState.ZERO_TORQUE)
            or self.e_stop_active
        ):
            self.send_zero_torque_commands()
            time.sleep(self.config.control_dt)

        if running:
            logging.info("Start signal received, moving to default position.")

    def move_to_default_pos(self):
        # Interpolation duration (seconds)
        self.interp_duration = self.config.interp_duration
        num_step = int(self.interp_duration / self.config.control_dt)

        # Drop any stale policy state before commanding the recovery/default pose.
        self.reset_control_state_for_default_pose()

        # Get current joint positions
        self.init_dof_pos_leg = self.get_joint_positions().copy()
        for i in range(magicbot.ARM_JOINT_NUM):
            self.init_dof_pos_arm[i] = self.arm_joint_state.joints[i].posL
        for i in range(magicbot.WAIST_JOINT_NUM):
            self.init_dof_pos_waist[i] = self.waist_joint_state.joints[i].posL
        for i in range(magicbot.HEAD_JOINT_NUM):
            self.init_dof_pos_head[i] = self.head_joint_state.joints[i].posL

        # Target positions
        self.interp_target_leg_pos = self.config.default_leg_angles.copy()
        self.arm_target_positions = self.config.default_arm_angles.copy()
        self.waist_target_positions = self.config.default_waist_angles.copy()
        self.head_target_positions = self.config.default_head_angles.copy()

        logging.info(f"move_to_default_pos in {self.interp_duration} seconds")

        interval = 0.002
        next_t = time.perf_counter() + interval

        for i in range(num_step + 1):
            if self.e_stop_active:
                logging.info("Emergency stop triggered during move_to_default_pos")
                self.state = ControllerState.ZERO_TORQUE
                self.send_zero_torque_commands()
                return

            # -------- Calculate interpolation ratio alpha --------
            alpha = i / num_step

            # -------- Linear interpolation target = start*(1-alpha) + end*alpha --------
            leg_target_positions = (
                self.init_dof_pos_leg * (1 - alpha)
                + self.interp_target_leg_pos * alpha
            )
            arm_target_positions = (
                self.init_dof_pos_arm * (1 - alpha)
                + self.arm_target_positions * alpha
            )
            waist_target_positions = (
                self.init_dof_pos_waist * (1 - alpha)
                + self.waist_target_positions * alpha
            )
            head_target_positions = (
                self.init_dof_pos_head * (1 - alpha)
                + self.head_target_positions * alpha
            )

            # -------- Send position control commands --------
            leg_kp, leg_kd, arm_kp, arm_kd, waist_kp, waist_kd, head_kp, head_kd = self._default_pose_gains(alpha)
            self.send_position_commands(
                leg_target_positions,
                [leg_kp, leg_kd],
                arm_target_positions,
                waist_target_positions,
                head_target_positions,
                np.zeros(magicbot.LEG_JOINT_NUM, dtype=np.float32),
                [arm_kp, arm_kd],
                [waist_kp, waist_kd],
                [head_kp, head_kd],
            )

            next_t += interval
            sleep_time = next_t - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)

        logging.info("move_to_default_pos done")
        self.reset_control_state_for_default_pose()
        self.state = ControllerState.DEFAULT_POSITION

    def default_pos_state(self):
        """Default position state, waiting for Key J or Button A signal"""
        logging.info("Enter default position state.")
        logging.info("Waiting for the Key J or Button A signal...")

        self.state = ControllerState.DEFAULT_POSITION

        interval = 0.002
        next_t = time.perf_counter() + interval

        while (
            self.cmd_btn[1] == False
            and running
            and self.state == ControllerState.DEFAULT_POSITION
            and not self.e_stop_active
        ):

            # Check emergency stop
            if self.e_stop_active:
                logging.info("Emergency stop triggered in default_pos_state")
                self.state = ControllerState.ZERO_TORQUE
                self.send_zero_torque_commands()
                return

            self.send_default_pose(1.0)

            next_t += interval
            sleep_time = next_t - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            time.sleep(self.config.control_dt)

        if running:
            logging.info("Key K or Button B pressed, starting active control.")
            self.reset_control_state_for_default_pose()
            self.state = ControllerState.ACTIVE_CONTROL

    def start_joystick_thread(self):
        """Start joystick reading thread"""
        self.joystick_thread = threading.Thread(target=self.joystick_loop)
        self.joystick_thread.daemon = True
        self.joystick_thread.start()

    def run_active_control(self):
        """Run active control"""
        # Ankle torque calculation and output: every simulation step (500 Hz, 0.002 s)
        # Policy inference period: every 10 simulation steps (50 Hz, 0.02 s)

        # Check emergency stop
        if self.e_stop_active:
            logging.info("Emergency stop triggered in active control")
            self.state = ControllerState.ZERO_TORQUE
            self.send_zero_torque_commands()

        self.counter += 1
        self.common_iter += 1

        # Get joint positions and velocities at 500 Hz
        qj = self.get_joint_positions()
        dqj = self.get_joint_velocities()

        # Policy inference period: every self.config.control_decimation simulation steps (50 Hz, 0.02 s)
        if self.counter % self.config.control_decimation == 0:
            quat, omega = self.get_imu_data()

            # Convert quaternion to gravity orientation
            quat_wxyz = np.array([quat[0], quat[1], quat[2], quat[3]], dtype=np.float32)
            rpy = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_euler("xyz", degrees=False)
            roll, pitch = float(rpy[0]), float(rpy[1])

            # ----- Odom observation -----
            odom_frame = np.zeros(self.num_odom_obs, dtype=np.float32)
            odom_frame[0] = roll
            odom_frame[1] = pitch
            odom_frame[2:14] = (qj - self.config.default_leg_angles) * self.config.dof_pos_scale
            odom_frame[14:26] = dqj * self.config.dof_vel_scale
            odom_frame[26:29] = omega * self.config.ang_vel_scale

            # Rolling history odometry cache: drop the oldest frame, add the current frame.
            self.history_odom[:, :-self.num_odom_obs] = self.history_odom[:, self.num_odom_obs:]
            self.history_odom[:, -self.num_odom_obs:] = odom_frame[None, :]

            # Odom inference
            odom_outputs = self.odom_inference([self.history_odom.astype(np.float32)])
            odom_vel = np.array(odom_outputs[0], dtype=np.float32).squeeze()
            self.odom_vel_raw = np.array(odom_vel[:3], dtype=np.float32)
            self.imu_yaw_rate = float(omega[2])
            self.actual_base_vel = np.array([self.odom_vel_raw[0], self.odom_vel_raw[1], self.imu_yaw_rate], dtype=np.float32)

            # ----- Policy observation -----
            policy_frame = np.zeros(self.policy_obs_dim, dtype=np.float32)
            cur_idx = 0
            policy_frame[cur_idx : cur_idx + 3] = odom_vel * self.config.lin_vel_scale
            cur_idx += 3

            policy_frame[cur_idx : cur_idx + 3] = omega * self.config.ang_vel_scale
            cur_idx += 3

            policy_frame[cur_idx] = roll
            policy_frame[cur_idx + 1] = pitch
            cur_idx += 2

            policy_frame[cur_idx : cur_idx + 3] = self.cmd * self.config.cmd_scale
            cur_idx += 3

            policy_frame[cur_idx : cur_idx + 12] = (qj - self.config.default_leg_angles) * self.config.dof_pos_scale
            cur_idx += 12

            policy_frame[cur_idx : cur_idx + 12] = dqj * self.config.dof_vel_scale
            cur_idx += 12

            policy_frame[cur_idx : cur_idx + 12] = self.action * self.config.action_scale
            cur_idx += 12

            if self.observation_use_gait_phase:
                phase = (self.common_iter * self.control_dt) / max(self.cycle_time, 1e-6)
                gait_sin, gait_cos, self.start_walking, self.last_gait_cos = self._compute_gait_phase(phase, self.cmd, self.start_walking, self.last_gait_cos)

                policy_frame[cur_idx] = gait_sin
                policy_frame[cur_idx + 1] = gait_cos

            # Rolling cache of historical policy observations
            self.history_obs[:, :-self.policy_obs_dim] = self.history_obs[:, self.policy_obs_dim:]
            self.history_obs[:, -self.policy_obs_dim:] = policy_frame[None, :]

            # Get arm and leg positions (before policy inference)
            arm_pos = self.get_arm_positions()
            leg_pos = qj
            current_policy_input = self.history_obs[:, -self.policy_obs_dim:].flatten()

            # Policy inference
            policy_outputs = self.policy_inference([self.history_obs.astype(np.float32)])
            self.action = np.array(policy_outputs[0], dtype=np.float32).squeeze()

        # Update target DOF positions every simulation step (500 Hz, 0.002 s).
        # Use the latest action: a new one on inference steps, otherwise reuse the previous one.
        actions_scaled = self.action * self.config.action_scale
        policy_target_dof_pos = actions_scaled + self.config.default_leg_angles
        if self.active_transition_counter < self.active_transition_steps:
            alpha = (self.active_transition_counter + 1) / self.active_transition_steps
            self.target_dof_pos = (
                self.config.default_leg_angles * (1 - alpha)
                + policy_target_dof_pos * alpha
            )
            self.active_transition_counter += 1
        else:
            self.target_dof_pos = policy_target_dof_pos

        current_arm_target = self.config.default_arm_angles.copy()

        # Send control commands at 500 Hz using the default arm target.
        self.send_position_commands(
            self.target_dof_pos,
            [self.config.leg_kp, self.config.leg_kd],
            current_arm_target,
            self.config.default_waist_angles,
            self.config.default_head_angles,
            self.config.leg_extra_kd,
        )

    def shutdown(self):
        """Shutdown controller"""
        self.stop_input_device()
        if self.robot:
            self.enter_damping_state()
            self.robot.disconnect()
            self.robot.shutdown()

def main():
    """Main function"""
    global running

    # Bind signal handler
    signal.signal(signal.SIGINT, signal_handler)
    logging.info("Robot model: %s", magicbot.get_robot_model())  # Print robot model

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="config file name in the configs folder", default="z1_12dof.yaml")
    args = parser.parse_args()

    config_path = f"configs/{args.config}"  # Adjust according to actual path
    config = Config(config_path)

    controller = MagicBotController(config)

    if not controller.robot:
        logging.error("Failed to initialize robot controller")
        return -1

    try:
        controller.start_joystick_thread()

        controller.zero_torque_state()

        if not controller.running:
            return 0

        controller.move_to_default_pos()

        if not controller.running:
            return 0

        controller.default_pos_state()

        if not controller.running:
            return 0

        interval = 0.002
        next_t = time.perf_counter() + interval

        logging.info("Starting active control loop, press Key X or Button Y to exit")
        while running and controller.state == ControllerState.ACTIVE_CONTROL:
            controller.run_active_control()

            if controller.cmd_btn[3] == True:
                logging.info("exit key or button pressed, exiting...")
                break

            next_t += interval
            sleep_time = next_t - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)

        controller.move_to_default_pos()

        if not running:
            return 0

        controller.default_pos_state()

        if not running:
            return 0

    except KeyboardInterrupt:
        logging.info("Keyboard interrupt received")
    except Exception as e:
        logging.error("Exception in control loop: %s", e)

    finally:
        logging.info("Shutting down controller...")
        controller.enter_damping_state()
        controller.shutdown()
        logging.info("Exit")


if __name__ == "__main__":
    main()