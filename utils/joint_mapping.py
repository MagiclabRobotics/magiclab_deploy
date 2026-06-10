"""Map Isaac-Lab policy joint order <-> MagicBot Z1 SDK joint groups."""

from __future__ import annotations

# Policy joint order (from ONNX metadata / Isaac Lab).
POLICY_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]

# (sdk_group, sdk_index) for each policy joint.
# SDK groups: leg (12), arm (10), waist (1), head (1).
POLICY_TO_SDK: list[tuple[str, int]] = [
    ("leg", 0),
    ("leg", 6),
    ("waist", 0),
    ("leg", 1),
    ("leg", 7),
    ("arm", 0),
    ("arm", 5),
    ("leg", 2),
    ("leg", 8),
    ("arm", 1),
    ("arm", 6),
    ("leg", 3),
    ("leg", 9),
    ("arm", 2),
    ("arm", 7),
    ("leg", 4),
    ("leg", 10),
    ("arm", 3),
    ("arm", 8),
    ("leg", 5),
    ("leg", 11),
    ("arm", 4),
    ("arm", 9),
]

NUM_POLICY_JOINTS = len(POLICY_JOINT_NAMES)
