"""Capture a deterministic episode using the viewer's native MuJoCo engine."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import mujoco
import numpy as np

from env.algae_env import AlgaeEnv, DRIVE_SPEED, POLICY_TIMESTEP, TURN_SPEED
from train.algae_policy import PolicyParams, policy_action


def make_recorder(env: AlgaeEnv):
    model = env.cpu_model
    scale = np.array([DRIVE_SPEED, DRIVE_SPEED, TURN_SPEED])
    numerical_warnings = (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
    )

    def record(params: PolicyParams, key: jax.Array) -> tuple[np.ndarray, np.ndarray]:
        weights = jax.device_get(params)
        if not all(np.isfinite(value).all() for value in weights):
            raise FloatingPointError("non-finite policy weights")
        initial, _ = env.reset(key)
        data = mujoco.MjData(model)
        data.qpos[:] = np.asarray(initial.physics.qpos)
        mujoco.mj_forward(model, data)
        positions = np.empty((env.episode_ticks + 1, model.nq), dtype=np.float32)
        contacts = np.zeros(env.episode_ticks, dtype=bool)
        positions[0] = data.qpos
        touching = False

        for tick in range(env.episode_ticks):
            obs = env.observation(data.qpos, data.qvel, tick, touching, xp=np)
            command = policy_action(weights, obs, xp=np) * scale
            touching = False
            for _ in range(env.substeps):
                env.robot.drive(data, command)
                mujoco.mj_step(model, data)
                touching |= env.contact_has_algae(data.contact.geom, data.contact.dist, xp=np)
            warned = any(data.warning[warning].number for warning in numerical_warnings)
            if warned or not np.isfinite(data.qpos).all() or not np.all(np.abs(data.qvel) < 500):
                raise FloatingPointError(f"invalid replay physics at tick {tick + 1}")
            positions[tick + 1] = data.qpos
            contacts[tick] = touching
        return positions, contacts

    return record


def save_recording(path: Path, positions: np.ndarray, contacts: np.ndarray) -> int:
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        np.savez_compressed(staged, qpos=positions, contact=contacts, timestep=POLICY_TIMESTEP)
        staged.replace(path)
    return int(contacts.sum())
