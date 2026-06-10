"""Reference motion loader (.npz), matching sim2sim_mujoco.py."""

from __future__ import annotations

import numpy as np


class Motion:
    def __init__(self, npz_path: str, anchor_body_index: int):
        data = np.load(npz_path)
        self.fps = int(np.atleast_1d(data["fps"])[0])
        self.joint_pos = data["joint_pos"].astype(np.float32)
        self.joint_vel = data["joint_vel"].astype(np.float32)
        self.body_pos_w = data["body_pos_w"].astype(np.float32)
        self.body_quat_w = data["body_quat_w"].astype(np.float32)
        self.T = self.joint_pos.shape[0]
        self.anchor_idx = anchor_body_index
        self.pelvis_idx = 0

        if not (0 <= self.anchor_idx < self.body_pos_w.shape[1]):
            raise ValueError(
                f"anchor_body_index={self.anchor_idx} out of range "
                f"(npz has {self.body_pos_w.shape[1]} bodies)"
            )

    def __len__(self) -> int:
        return self.T

    def joint_pos_at(self, t: int) -> np.ndarray:
        return self.joint_pos[t % self.T]

    def joint_vel_at(self, t: int) -> np.ndarray:
        return self.joint_vel[t % self.T]

    def anchor_quat_at(self, t: int) -> np.ndarray:
        return self.body_quat_w[t % self.T, self.anchor_idx]

    def pelvis_quat_at(self, t: int) -> np.ndarray:
        return self.body_quat_w[t % self.T, self.pelvis_idx]
