"""A single-robot REEFSCAPE station-to-reef drill with timed mechanisms."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np

from env.algae_env import EPISODE_TICKS, POLICY_TIMESTEP
from env.coral_scene import REEF_COLUMNS, REEF_LEVELS, load_coral_scene
from eval.swerve import Swerve, rotate, wrap

ACTION_SIZE = 5
OBSERVATION_SIZE = 25
INTAKE_TICKS = round(1 / POLICY_TIMESTEP)
SCORE_TICKS = round(2 / POLICY_TIMESTEP)
LEVEL_POINTS = (2, 3, 4, 5)
DRIVE_SCALE = (2.2, 2.2, 2.5)
CORAL_DISCOUNT = .999
DISTANCE_WEIGHT = .10
HEADING_WEIGHT = .02
EMPTY_OFFSET = .30
TARGET_DISTANCE_SCALE = 3.0
DOCK_YAW_COS = 3
HAS_CORAL = 19
CAN_INTAKE = 21
CAN_SCORE = 22
STAGES = ("finish", "deliver", "cycle")
STATION_RADIUS = .22
REEF_RADIUS = .15
REEF_CLEARANCE = 1.54
REEF_WAYPOINT_RADIUS = 1.96
IDLE, INTAKE, SCORE = 0, 1, 2
EMPTY, PRELOAD, FROM_STATION = 0, 1, 2


class Mechanism(NamedTuple):
    cargo: jax.Array
    occupied: jax.Array
    operation: jax.Array
    slot: jax.Array
    elapsed: jax.Array
    points: jax.Array
    pickups: jax.Array
    scores: jax.Array
    cycles: jax.Array
    reef_goal: jax.Array


class State(NamedTuple):
    physics: mjx.Data
    mechanism: Mechanism
    tick: jax.Array
    healthy: jax.Array


class Docking(NamedTuple):
    station: jax.Array
    column: jax.Array
    level: jax.Array
    can_intake: jax.Array
    can_score: jax.Array


def highest_available(occupied, *, xp):
    return xp.max(xp.where(xp.any(~occupied, axis=1), xp.arange(REEF_LEVELS), -1))


def aligned(dock, pose, velocity, radius, *, xp):
    return (
        (xp.sum((dock[..., :2] - pose[..., :2]) ** 2, axis=-1) <= radius ** 2)
        & (xp.abs(wrap(dock[..., 2] - pose[..., 2], xp=xp)) <= .26)
        & (xp.sum(velocity[..., :2] ** 2, axis=-1) <= .30 ** 2)
        & (xp.abs(velocity[..., 2]) <= .45)
    )


def route_waypoint(position, target, center, *, scoring, xp):
    """Return a waypoint around the reef if the approach crosses its clearance circle."""
    relative = position - center
    outward = -xp.stack((xp.cos(target[2]), xp.sin(target[2])))
    # In front of the scoring face, the last segment can safely enter the clearance circle.
    on_approach_side = xp.sum((position - target[:2]) * outward) >= -.045
    standoff = xp.where(scoring & ~on_approach_side, .44, 0)
    destination = target[:2] + standoff * outward
    segment = destination - position
    progress = xp.clip(-xp.sum(relative * segment) / xp.maximum(xp.sum(segment ** 2), 1e-8), 0, 1)
    clearance = xp.linalg.norm(relative + progress * segment)
    current_angle = xp.arctan2(relative[1], relative[0])
    target_angle = xp.arctan2(destination[1] - center[1], destination[0] - center[0])
    angle = current_angle + xp.clip(wrap(target_angle - current_angle, xp=xp), -.48, .48)
    around = center + REEF_WAYPOINT_RADIUS * xp.stack((xp.cos(angle), xp.sin(angle)))
    return xp.where((clearance < REEF_CLEARANCE) & ~(scoring & on_approach_side), around, destination)


class CoralEnv:
    def __init__(self, stage: str = "cycle", episode_ticks: int = EPISODE_TICKS, prefill_l4: int = 0):
        if stage not in STAGES or episode_ticks < 1:
            raise ValueError("use a known coral stage and a positive episode length")
        if not 0 <= prefill_l4 <= REEF_COLUMNS or (prefill_l4 and stage != "cycle"):
            raise ValueError("L4 prefill must be between 0 and 12 and requires the cycle stage")
        scene = load_coral_scene()
        self.cpu_model = scene.model
        self.model = mjx.put_model(scene.model, impl="jax")
        self.initial_data = mjx.make_data(self.model)
        self.robot = Swerve.from_model(scene.model, "robot_")
        self.origin = scene.model.body("robot_chassis").pos[:2].copy()
        self.stations, self.reef = scene.stations, scene.reef
        self.reef_center = scene.reef[:, :2].mean(axis=0)
        self.stage = stage
        self.episode_ticks = episode_ticks
        self.prefill_l4 = prefill_l4
        self.substeps = round(POLICY_TIMESTEP / scene.model.opt.timestep)

    def robot_pose(self, qpos, *, xp):
        pose = qpos[self.robot.pose]
        return pose + xp.asarray([*self.origin, 0], dtype=pose.dtype)

    def docks(self, mechanism, pose, velocity, *, xp):
        stations, reef = xp.asarray(self.stations), xp.asarray(self.reef)
        station = xp.argmin(xp.sum((stations[:, :2] - pose[:2]) ** 2, axis=1))
        level = highest_available(mechanism.occupied, xp=xp)
        available = ~mechanism.occupied[xp.maximum(level, 0)]
        distances = xp.sum((reef[:, :2] - pose[:2]) ** 2, axis=1)
        column = xp.argmin(xp.where(available, distances, xp.inf))
        return Docking(
            station, column, level,
            (mechanism.cargo == EMPTY) & aligned(stations[station], pose, velocity, STATION_RADIUS, xp=xp),
            (mechanism.cargo != EMPTY) & (level >= 0) & aligned(reef[column], pose, velocity, REEF_RADIUS, xp=xp),
        )

    def command(self, mechanism, qpos, qvel, action, *, xp):
        pose, velocity = self.robot_pose(qpos, xp=xp), qvel[self.robot.chassis_dofs]
        docks = self.docks(mechanism, pose, velocity, xp=xp)
        new_intake = (action[3] > .1) & docks.can_intake
        new_score = (action[4] > .1) & docks.can_score
        idle = mechanism.operation == IDLE
        requested = xp.where(new_intake, INTAKE, xp.where(new_score, SCORE, IDLE))
        slot = xp.where(new_intake, docks.station, xp.maximum(docks.level, 0) * REEF_COLUMNS + docks.column)
        mechanism = mechanism._replace(
            operation=xp.where(idle, requested, mechanism.operation).astype(xp.int32),
            slot=xp.where(idle & (requested != IDLE), slot, mechanism.slot).astype(xp.int32),
        )
        # Hold the chassis while its intake or elevator is moving.
        drive = xp.where(mechanism.operation == IDLE, xp.clip(action[:3], -1, 1), 0)
        return mechanism, drive * xp.asarray(DRIVE_SCALE, dtype=drive.dtype)

    def tick_mechanism(self, mechanism, qpos, qvel, *, xp):
        pose, velocity = self.robot_pose(qpos, xp=xp), qvel[self.robot.chassis_dofs]
        mode, slot = mechanism.operation, mechanism.slot
        level, column = slot // REEF_COLUMNS, slot % REEF_COLUMNS
        station = xp.asarray(self.stations)[xp.minimum(slot, len(self.stations) - 1)]
        reef = xp.asarray(self.reef)[column]
        intake_ok = (mode == INTAKE) & (mechanism.cargo == EMPTY) & aligned(
            station, pose, velocity, STATION_RADIUS, xp=xp,
        )
        score_ok = (
            (mode == SCORE) & (mechanism.cargo != EMPTY)
            & (level == highest_available(mechanism.occupied, xp=xp))
            & ~mechanism.occupied[level, column] & aligned(reef, pose, velocity, REEF_RADIUS, xp=xp)
        )
        elapsed = mechanism.elapsed + 1
        picked_up = intake_ok & (elapsed >= INTAKE_TICKS)
        scored = score_ok & (elapsed >= SCORE_TICKS)
        keep_running = (intake_ok | score_ok) & ~(picked_up | scored)
        occupied = mechanism.occupied | (
            scored & (xp.arange(REEF_LEVELS * REEF_COLUMNS).reshape(REEF_LEVELS, REEF_COLUMNS) == slot)
        )
        goal = self.docks(mechanism, pose, velocity, xp=xp).column
        points = xp.where(scored, xp.asarray(LEVEL_POINTS, dtype=xp.int32)[level], 0).astype(xp.int32)
        return Mechanism(
            xp.where(picked_up, FROM_STATION, xp.where(scored, EMPTY, mechanism.cargo)).astype(xp.int32),
            occupied,
            xp.where(keep_running, mode, IDLE).astype(xp.int32),
            xp.where(keep_running, slot, 0).astype(xp.int32),
            xp.where(keep_running, elapsed, 0).astype(xp.int32),
            mechanism.points + points,
            mechanism.pickups + picked_up.astype(xp.int32),
            mechanism.scores + scored.astype(xp.int32),
            mechanism.cycles + (scored & (mechanism.cargo == FROM_STATION)).astype(xp.int32),
            xp.where(picked_up, goal, xp.where(scored, -1, mechanism.reef_goal)).astype(xp.int32),
        )

    def observation(self, qpos, qvel, mechanism, tick, *, xp):
        robot = self.robot
        pose, velocity = self.robot_pose(qpos, xp=xp), qvel[robot.chassis_dofs]
        docks = self.docks(mechanism, pose, velocity, xp=xp)
        held = mechanism.cargo != EMPTY
        goal = xp.maximum(mechanism.reef_goal, 0)
        goal_open = (mechanism.reef_goal >= 0) & (docks.level >= 0) & ~mechanism.occupied[xp.maximum(docks.level, 0), goal]
        column = xp.where(goal_open, goal, docks.column)
        target = xp.where(held, xp.asarray(self.reef)[column], xp.asarray(self.stations)[docks.station])
        waypoint = route_waypoint(pose[:2], target, xp.asarray(self.reef_center), scoring=held, xp=xp)
        delta = rotate(waypoint - pose[:2], -pose[2], xp=xp) / TARGET_DISTANCE_SCALE
        bearing = wrap(target[2] - pose[2], xp=xp)
        steering = qpos[robot.steer_angles] + robot.mount_angles
        duration = xp.where(mechanism.operation == INTAKE, INTAKE_TICKS, SCORE_TICKS)
        return xp.concatenate((
            delta,
            xp.stack((xp.sin(bearing), xp.cos(bearing))),
            rotate(velocity[:2], -pose[2], xp=xp) / DRIVE_SCALE[0],
            (velocity[2] / DRIVE_SCALE[2]).reshape(1),
            xp.sin(steering), xp.cos(steering),
            qvel[robot.wheel_dofs] / robot.max_drive_speed,
            xp.asarray([held, mechanism.elapsed / duration, docks.can_intake, docks.can_score,
                        (docks.level + 1) / REEF_LEVELS, 1 - tick / self.episode_ticks], dtype=xp.float32),
        )).astype(xp.float32)

    def reset(self, key: jax.Array) -> tuple[State, jax.Array]:
        dock_key, pose_key = jax.random.split(key)
        empty = self.stage == "cycle"
        poses = jnp.asarray(self.stations if empty else self.reef)
        dock = poses[jax.random.randint(dock_key, (), 0, len(poses))]
        noise = jax.random.uniform(pose_key, (3,), minval=-1, maxval=1)
        ranges = {"finish": (0., .04, .10), "deliver": (.45, .33, .45), "cycle": (.38, .40, .65)}
        center, spread, yaw_spread = ranges[self.stage]
        retreat = center + noise[0] * spread
        lateral = noise[1] * (.035 if self.stage == "finish" else .14)
        offset = rotate(jnp.stack((-retreat, lateral)), dock[2], xp=jnp)
        angles = (dock[2] + noise[2] * yaw_spread).reshape(1)
        pose = jnp.concatenate((dock[:2] + offset - self.origin, angles))
        data = self.initial_data.replace(qpos=self.initial_data.qpos.at[self.robot.pose].set(pose))
        zero = jnp.int32(0)
        occupied = jnp.zeros((REEF_LEVELS, REEF_COLUMNS), dtype=bool)
        if self.prefill_l4:
            count_key, slots_key = jax.random.split(jax.random.fold_in(key, 1))
            count = jax.random.randint(count_key, (), 0, self.prefill_l4 + 1)
            ranks = jax.random.permutation(slots_key, REEF_COLUMNS)
            occupied = occupied.at[-1].set(ranks < count)
        mechanism = Mechanism(
            jnp.int32(EMPTY if empty else PRELOAD), occupied,
            zero, zero, zero, zero, zero, zero, zero, jnp.int32(-1),
        )
        state = State(data, mechanism, zero, jnp.bool_(True))
        return state, self.observation(data.qpos, data.qvel, mechanism, zero, xp=jnp)

    def step(self, state: State, action: jax.Array) -> tuple[State, jax.Array, jax.Array, jax.Array]:
        robot = self.robot
        mechanism, command = self.command(state.mechanism, state.physics.qpos, state.physics.qvel, action, xp=jnp)

        def substep(_, data):
            steer, drive, chassis, wheels = robot.drive_inputs(data.qpos, data.qvel, command, xp=jnp)
            ctrl = data.ctrl.at[robot.steer_motors].set(steer).at[robot.drive_motors].set(drive)
            force = data.qfrc_applied.at[robot.chassis_dofs].set(chassis).at[robot.wheel_dofs].set(wheels)
            return mjx.step(self.model, data.replace(ctrl=ctrl, qfrc_applied=force))

        data = jax.lax.fori_loop(0, self.substeps, substep, state.physics)
        healthy = jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.abs(data.qvel) < 500)
        mechanism = jax.lax.cond(
            healthy, lambda: self.tick_mechanism(mechanism, data.qpos, data.qvel, xp=jnp), lambda: state.mechanism,
        )
        next_state = State(data, mechanism, state.tick + 1, healthy)
        obs = jnp.where(healthy, self.observation(data.qpos, data.qvel, mechanism, next_state.tick, xp=jnp), 0)
        points = (mechanism.points - state.mechanism.points).astype(jnp.float32)
        finished = (
            ~healthy | (next_state.tick >= self.episode_ticks) | jnp.all(mechanism.occupied)
            | ((self.stage != "cycle") & (mechanism.scores > 0))
        )
        return next_state, obs, points, finished

    def training_step(self, state: State, action: jax.Array):
        next_state, obs, points, done = self.step(state, action)
        before = self.observation(state.physics.qpos, state.physics.qvel, state.mechanism, state.tick, xp=jnp)
        # Use a bounded potential so proximity is guidance rather than a repeatable event reward.
        def potential(observation):
            distance = jnp.minimum(jnp.linalg.norm(observation[:2]) * TARGET_DISTANCE_SCALE, 8)
            return -(DISTANCE_WEIGHT * distance + HEADING_WEIGHT * (1 - observation[DOCK_YAW_COS])
                     + EMPTY_OFFSET * (1 - observation[HAS_CORAL]))

        progress = jnp.where(done, 0, CORAL_DISCOUNT * potential(obs)) - potential(before)
        reward = jnp.where(next_state.healthy, points + progress, 0)
        return next_state, obs, reward, done
