"""Play a match in native MuJoCo, optionally recording frames for the viewer."""

from pathlib import Path
from typing import NamedTuple

import jax
import mujoco
import numpy as np

from env.coral_alliance import AGENTS, JAM_GRACE_TICKS, CoralAllianceEnv
from env.coral_env import POLICY_TIMESTEP
from train.alliance_policy import actor_critic
from train.coral_recording import check_physics, save_coral_replay
from train.policy import PolicyParams


class MatchResult(NamedTuple):
    points: int
    cycles: np.ndarray
    levels: np.ndarray
    contact_ticks: int
    jam_ticks: int
    scores: np.ndarray
    pickups: np.ndarray

    def describe(self):
        return (f"team points {self.points} | cycles per robot {self.cycles.tolist()} | "
                f"L1-L4 scores {self.levels.tolist()} | bumper contact ticks {self.contact_ticks} | "
                f"wedged seconds {self.jam_ticks * POLICY_TIMESTEP:.2f}")


def play_match(env: CoralAllianceEnv, control, key, path=None, *, initial=None, max_ticks=None, stop_when=None):
    if initial is None:
        initial, _ = env.reset(key)
    mechanism = jax.device_get(initial.mechanism)
    start_occupied = mechanism.occupied
    model = env.cpu_model
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(initial.physics.qpos)
    mujoco.mj_forward(model, data)
    qpos, cargo, occupied, points = [], [], [], []
    if path is not None:
        qpos.append(data.qpos.copy())
        cargo.append(mechanism.cargo)
        occupied.append(mechanism.occupied)
        points.append(int(mechanism.points.sum()))
    contact_ticks = jam_ticks = 0
    jam_age = np.zeros((AGENTS, AGENTS), dtype=np.int32)
    ticks = env.episode_ticks if max_ticks is None else min(env.episode_ticks, max_ticks)

    for tick in range(ticks):
        actions = control(data, mechanism, tick, jam_age)
        mechanism, commands = env.command(mechanism, data.qpos, data.qvel, actions, xp=np)
        pairs = np.zeros_like(jam_age, dtype=bool)
        for _ in range(env.substeps):
            for robot, command in zip(env.robots, commands):
                robot.drive(data, command)
            mujoco.mj_step(model, data)
            pairs |= env.bumper_pairs(data.contact.geom, data.contact.dist, xp=np)
        check_physics(data, tick + 1)
        mechanism = env.tick_mechanism(mechanism, data.qpos, data.qvel, xp=np)
        jam_age = env.update_jams(jam_age, pairs, data.qvel, xp=np)
        contact_ticks += int(pairs.any())
        jam_ticks += int((jam_age >= JAM_GRACE_TICKS).any())
        if path is not None:
            qpos.append(data.qpos.copy())
            cargo.append(mechanism.cargo)
            occupied.append(mechanism.occupied)
            points.append(int(mechanism.points.sum()))
        if env.finished(mechanism, tick + 1, xp=np) or (stop_when is not None and stop_when(mechanism)):
            break

    if path is not None:
        save_coral_replay(path, "coral_alliance", qpos, cargo, occupied, points)
    levels = (mechanism.occupied & ~start_occupied).sum(axis=1)
    return MatchResult(int(mechanism.points.sum()), mechanism.cycles, levels, contact_ticks, jam_ticks,
                       mechanism.scores, mechanism.pickups)


def driving_control(env, params):
    weights = jax.device_get(params)

    def control(data, mechanism, tick, _):
        obs = env.observation(data.qpos, data.qvel, mechanism, tick, xp=np)
        mean, _, _ = actor_critic(weights, obs, xp=np)
        return np.tanh(mean)

    return control


def capture_episode(env: CoralAllianceEnv, params: PolicyParams, key: jax.Array, path: Path) -> str:
    if not all(np.isfinite(value).all() for value in jax.device_get(params)):
        raise FloatingPointError("non-finite alliance policy weights")
    return play_match(env, driving_control(env, params), key, path).describe()
