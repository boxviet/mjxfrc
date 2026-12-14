"""Single-robot MJX task for making and maintaining contact with algae."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from eval.swerve import Swerve, rotate

ASSET = Path(__file__).resolve().parents[1] / "assets" / "reefscape_solo.xml"
ACTION_SIZE = 3
OBSERVATION_SIZE = 21
POLICY_TIMESTEP = 0.020
EPISODE_SECONDS = 120
EPISODE_TICKS = round(EPISODE_SECONDS / POLICY_TIMESTEP)
DRIVE_SPEED = 3.0
TURN_SPEED = 3.0
TARGET_DISTANCE_SCALE = 5.0
APPROACH_REWARD = 2.0


class State(NamedTuple):
    physics: mjx.Data
    tick: jax.Array
    touching: jax.Array
    healthy: jax.Array


class AlgaeEnv:
    def __init__(self, episode_ticks: int = EPISODE_TICKS):
        if episode_ticks < 1:
            raise ValueError("episode_ticks must be positive")
        model = mujoco.MjModel.from_xml_path(str(ASSET))
        self.cpu_model = model
        self.model = mjx.put_model(model, impl="jax")
        self.initial_data = mjx.make_data(self.model)
        self.robot = Swerve.from_model(model, "robot_")
        self.origin = model.body("robot_chassis").pos[:2].copy()
        self.substeps = round(POLICY_TIMESTEP / model.opt.timestep)
        self.episode_ticks = episode_ticks
        self.bumper = model.geom("robot_bumper_collision").id

        algae = [model.body(i) for i in range(model.nbody) if "_algae" in model.body(i).name]
        joints = [model.joint(int(body.jntadr[0])) for body in algae]
        self.algae_pos = np.array([joint.qposadr[0] for joint in joints])[:, None] + np.arange(2)
        self.algae_vel = np.array([joint.dofadr[0] for joint in joints])[:, None] + np.arange(2)
        mask = np.zeros(model.ngeom, dtype=bool)
        mask[[int(body.geomadr[0]) for body in algae]] = True
        self.algae_geoms = mask

    def algae_offsets(self, qpos):
        return qpos[self.algae_pos] - (self.origin + qpos[self.robot.pose[:2]])

    def observe(self, state: State) -> jax.Array:
        return self.observation(state.physics.qpos, state.physics.qvel, state.tick, state.touching, xp=jnp)

    def observation(self, qpos, qvel, tick, touching, *, xp):
        robot = self.robot
        yaw = qpos[robot.pose[2]]
        velocity = qvel[robot.chassis_dofs]
        offsets = self.algae_offsets(qpos)
        nearest = xp.argmin(xp.sum(offsets ** 2, axis=1))
        relative_velocity = qvel[self.algae_vel][nearest] - velocity[:2]
        steering = qpos[robot.steer_angles] + robot.mount_angles
        return xp.concatenate((
            rotate(offsets[nearest], -yaw, xp=xp) / TARGET_DISTANCE_SCALE,
            rotate(relative_velocity, -yaw, xp=xp) / DRIVE_SPEED,
            rotate(velocity[:2], -yaw, xp=xp) / DRIVE_SPEED,
            (velocity[2] / TURN_SPEED).reshape(1),
            xp.sin(steering),
            xp.cos(steering),
            qvel[robot.wheel_dofs] / robot.max_drive_speed,
            xp.asarray([touching, 1 - tick / self.episode_ticks], dtype=qpos.dtype),
        )).astype(xp.float32)

    def reset(self, key: jax.Array) -> tuple[State, jax.Array]:
        xy_key, yaw_key = jax.random.split(key)
        # Spawn in the open blue-side lane with a different target bearing each episode.
        xy = jax.random.uniform(xy_key, (2,), minval=jnp.array([6.55, 1.15]),
                                maxval=jnp.array([7.25, 6.9]))
        yaw = jax.random.uniform(yaw_key, (), minval=-jnp.pi, maxval=jnp.pi)
        pose = jnp.concatenate((xy - self.origin, yaw.reshape(1)))
        data = self.initial_data.replace(qpos=self.initial_data.qpos.at[self.robot.pose].set(pose))
        state = State(data, jnp.int32(0), jnp.bool_(False), jnp.bool_(True))
        return state, self.observe(state)

    def touching_algae(self, data: mjx.Data) -> jax.Array:
        contact = data._impl.contact
        return self.contact_has_algae(contact.geom, contact.dist, xp=jnp)

    def contact_has_algae(self, geoms, distances, *, xp):
        algae = (geoms >= 0) & xp.asarray(self.algae_geoms)[xp.maximum(geoms, 0)]
        bumper = geoms == self.bumper
        pair = (bumper[:, 0] & algae[:, 1]) | (algae[:, 0] & bumper[:, 1])
        return xp.any(pair & (distances <= 0))

    def step(self, state: State, action: jax.Array) -> tuple[State, jax.Array, jax.Array, jax.Array]:
        robot = self.robot
        command = jnp.clip(action, -1, 1) * jnp.asarray([DRIVE_SPEED, DRIVE_SPEED, TURN_SPEED])

        def physics_step(_, carry):
            data, touched = carry
            steer, drive, chassis, wheels = robot.drive_inputs(data.qpos, data.qvel, command, xp=jnp)
            ctrl = data.ctrl.at[robot.steer_motors].set(steer).at[robot.drive_motors].set(drive)
            force = data.qfrc_applied.at[robot.chassis_dofs].set(chassis).at[robot.wheel_dofs].set(wheels)
            data = mjx.step(self.model, data.replace(ctrl=ctrl, qfrc_applied=force))
            return data, touched | self.touching_algae(data)

        data, touched = jax.lax.fori_loop(0, self.substeps, physics_step, (state.physics, jnp.bool_(False)))
        healthy = jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.abs(data.qvel) < 500)
        state_next = State(data, state.tick + 1, touched & healthy, healthy)
        before = jnp.min(jnp.linalg.norm(self.algae_offsets(state.physics.qpos), axis=1))
        after = jnp.min(jnp.linalg.norm(self.algae_offsets(data.qpos), axis=1))
        progress = APPROACH_REWARD * jnp.clip(before - after, -.05, .05)
        reward = jnp.where(healthy, jnp.where(touched, 1.0, progress), 0)
        obs = jnp.where(healthy, self.observe(state_next), 0)
        return state_next, obs, reward, ~healthy | (state_next.tick >= self.episode_ticks)
