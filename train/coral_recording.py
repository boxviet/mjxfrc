"""Record a coral policy and its mechanism state using native MuJoCo."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import mujoco
import numpy as np

from env.coral_env import CoralEnv, POLICY_TIMESTEP
from train.policy import PolicyParams, network

NUMERICAL_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC,
)


def check_physics(data: mujoco.MjData, tick: int) -> None:
    if (any(data.warning[warning].number for warning in NUMERICAL_WARNINGS)
            or not np.isfinite(data.qpos).all() or not (np.abs(data.qvel) < 500).all()):
        raise FloatingPointError(f"invalid coral replay physics at tick {tick}")


def save_coral_replay(path: Path, scene: str, qpos, cargo, occupied, points) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        np.savez_compressed(
            staged, scene=scene, qpos=np.asarray(qpos, dtype=np.float32), timestep=POLICY_TIMESTEP,
            cargo=cargo, occupied=occupied, points=points,
        )
        staged.replace(path)


class NativeCoralEpisode:
    """Run the same docking gates and swerve controller with native MuJoCo."""

    def __init__(self, env: CoralEnv, key: jax.Array):
        self.env = env
        initial, _ = env.reset(key)
        self.mechanism = jax.device_get(initial.mechanism)
        self.data = mujoco.MjData(env.cpu_model)
        self.data.qpos[:] = np.asarray(initial.physics.qpos)
        mujoco.mj_forward(env.cpu_model, self.data)
        self.tick = 0

    def observe(self):
        return self.env.observation(self.data.qpos, self.data.qvel, self.mechanism, self.tick, xp=np)

    def step(self, action):
        env, data = self.env, self.data
        mechanism, command = env.command(self.mechanism, data.qpos, data.qvel, action, xp=np)
        for _ in range(env.substeps):
            env.robot.drive(data, command)
            mujoco.mj_step(env.cpu_model, data)
        check_physics(data, self.tick + 1)
        self.mechanism = env.tick_mechanism(mechanism, data.qpos, data.qvel, xp=np)
        self.tick += 1

    @property
    def done(self):
        mechanism = self.mechanism
        return (self.tick >= self.env.episode_ticks or mechanism.occupied.all()
                or (self.env.stage != "cycle" and mechanism.scores > 0))


def capture_episode(env: CoralEnv, params: PolicyParams, key: jax.Array, path: Path) -> str:
    weights = jax.device_get(params)
    if not all(np.isfinite(value).all() for value in weights):
        raise FloatingPointError("non-finite policy weights")
    episode = NativeCoralEpisode(env, key)
    qpos, cargo, occupied, points = [], [], [], []

    def append_frame():
        qpos.append(episode.data.qpos.copy())
        cargo.append(episode.mechanism.cargo)
        occupied.append(episode.mechanism.occupied)
        points.append(episode.mechanism.points)

    append_frame()
    while not episode.done:
        mean, _, _ = network(weights, episode.observe(), xp=np)
        episode.step(np.tanh(mean))
        append_frame()

    save_coral_replay(path, "coral", qpos, cargo, occupied, points)
    mechanism = episode.mechanism
    distinct_columns = np.any(mechanism.occupied & ~occupied[0], axis=0).sum()
    return (f"station pickups {int(mechanism.pickups)} | scores {int(mechanism.scores)} | "
            f"station-to-reef cycles {int(mechanism.cycles)} | distinct columns {int(distinct_columns)} | "
            f"points {int(mechanism.points)}")
