"""Three swerve robots sharing the blue stations and reef."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from mujoco import mjx
import numpy as np

from env.coral_env import (
    ACTION_SIZE, CORAL_DISCOUNT, DISTANCE_WEIGHT, DOCK_YAW_COS, DRIVE_SCALE, EMPTY,
    EMPTY_OFFSET, EPISODE_TICKS, FROM_STATION, HAS_CORAL, HEADING_WEIGHT, IDLE,
    INTAKE, INTAKE_TICKS, LEVEL_POINTS, POLICY_TIMESTEP, PRELOAD, REEF_RADIUS,
    SCORE, SCORE_TICKS, STATION_RADIUS, TARGET_DISTANCE_SCALE, Docking, Mechanism,
    aligned, route_waypoint,
)
from env.coral_env import OBSERVATION_SIZE as SOLO_OBSERVATION_SIZE
from env.coral_scene import ALLIANCE_PREFIXES, REEF_COLUMNS, REEF_LEVELS, load_coral_scene
from eval.swerve import Swerve, rotate, wrap

AGENTS = len(ALLIANCE_PREFIXES)
STATIONS = 2
OBSERVATION_SIZE = SOLO_OBSERVATION_SIZE + (AGENTS - 1) * 10 + STATIONS * 3 + REEF_COLUMNS * 4
STAGES = ("finish", "cycle")
JAM_GRACE_TICKS = round(.5 / POLICY_TIMESTEP)
JAM_COST = .25 * POLICY_TIMESTEP


class State(NamedTuple):
    physics: mjx.Data
    mechanism: Mechanism
    tick: jax.Array
    healthy: jax.Array
    bumper_contact: jax.Array
    jam_age: jax.Array

    @property
    def jammed(self):
        # Reduce robot pairs while preserving any leading batch axes.
        return (self.jam_age >= JAM_GRACE_TICKS).any(axis=(-2, -1))


def open_levels(occupied, *, xp):
    """The highest free level of each individual stack, or -1 for a full stack."""
    levels = xp.arange(REEF_LEVELS)[:, None]
    return xp.max(xp.where(~occupied, levels, -1), axis=0)


def reservations(owners, slots, count, *, xp):
    return xp.any(owners[:, None] & (slots[:, None] == xp.arange(count)), axis=0)


def grant(requests, slots, priority, taken, *, xp):
    """Resolve simultaneous requests against a snapshot of occupied resources."""
    contenders = requests[:, None] & (slots[:, None] == xp.arange(len(taken))) & ~taken
    winners = xp.argmin(xp.where(contenders, priority[:, None], xp.inf), axis=0)
    return xp.any(contenders & (xp.arange(AGENTS)[:, None] == winners), axis=1)


class CoralAllianceEnv:
    def __init__(self, stage: str = "cycle", episode_ticks: int = EPISODE_TICKS, prefill_l4: int = 0):
        if stage not in STAGES or episode_ticks < 1:
            raise ValueError("use a known alliance stage and a positive episode length")
        if not 0 <= prefill_l4 <= REEF_COLUMNS or (prefill_l4 and stage != "cycle"):
            raise ValueError("L4 prefill must be between 0 and 12 and requires the cycle stage")
        scene = load_coral_scene(alliance=True)
        self.cpu_model = scene.model
        self.model = mjx.put_model(scene.model, impl="jax")
        self.initial_data = mjx.make_data(self.model)
        self.robots = tuple(Swerve.from_model(scene.model, prefix) for prefix in ALLIANCE_PREFIXES)
        self.pose_indices = np.stack([robot.pose for robot in self.robots])
        self.velocity_indices = np.stack([robot.chassis_dofs for robot in self.robots])
        self.origins = np.stack([scene.model.body(prefix + "chassis").pos for prefix in ALLIANCE_PREFIXES])
        self.bumper_owner = np.full(scene.model.ngeom, -1, dtype=np.int32)
        for owner, prefix in enumerate(ALLIANCE_PREFIXES):
            self.bumper_owner[scene.model.geom(prefix + "bumper_collision").id] = owner
        self.stations, self.reef = scene.stations, scene.reef
        self.reef_center = self.reef[:, :2].mean(axis=0)
        self.stage = stage
        self.episode_ticks = episode_ticks
        self.prefill_l4 = prefill_l4
        self.substeps = round(POLICY_TIMESTEP / scene.model.opt.timestep)

    def poses(self, qpos):
        return qpos[self.pose_indices] + self.origins

    def busy_resources(self, mechanism, *, xp):
        stations = reservations(mechanism.operation == INTAKE, mechanism.slot, STATIONS, xp=xp)
        stacks = reservations(mechanism.operation == SCORE, mechanism.slot % REEF_COLUMNS, REEF_COLUMNS, xp=xp)
        return stations, stacks

    def preferred_reef_columns(self, mechanism, pose, levels, busy_stacks, *, xp):
        """Guide loaded robots toward L4 while keeping any aligned stack legal."""
        open_stacks = levels >= 0
        free_stacks = open_stacks & ~busy_stacks
        candidates = xp.where(xp.any(free_stacks), free_stacks, open_stacks)
        l4 = candidates & (levels == REEF_LEVELS - 1)
        preferred = xp.where(xp.any(l4), l4, candidates)
        distance = xp.sum((xp.asarray(self.reef)[None, :, :2] - pose[:, None, :2]) ** 2, axis=-1)
        nearest = xp.argmin(xp.where(preferred, distance, xp.inf), axis=1)
        goal = xp.maximum(mechanism.reef_goal, 0)
        keep_goal = (mechanism.reef_goal >= 0) & preferred[goal]
        column = xp.where(keep_goal, goal, nearest)
        return xp.where(mechanism.operation == SCORE, mechanism.slot % REEF_COLUMNS, column)

    def docks(self, mechanism, pose, velocity, *, xp):
        stations, reef = xp.asarray(self.stations), xp.asarray(self.reef)
        station_distance = xp.sum((stations[None, :, :2] - pose[:, None, :2]) ** 2, axis=-1)
        station = xp.argmin(station_distance, axis=1)
        levels = open_levels(mechanism.occupied, xp=xp)
        reef_distance = xp.sum((reef[None, :, :2] - pose[:, None, :2]) ** 2, axis=-1)
        column = xp.argmin(xp.where(levels >= 0, reef_distance, xp.inf), axis=1)
        level = levels[column]
        busy_stations, busy_stacks = self.busy_resources(mechanism, xp=xp)
        idle = mechanism.operation == IDLE
        can_intake = (idle & (mechanism.cargo == EMPTY) & ~busy_stations[station]
                      & aligned(stations[station], pose, velocity, STATION_RADIUS, xp=xp))
        can_score = (idle & (mechanism.cargo != EMPTY) & (level >= 0) & ~busy_stacks[column]
                     & aligned(reef[column], pose, velocity, REEF_RADIUS, xp=xp))
        return Docking(station, column, level, can_intake, can_score)

    def command(self, mechanism, qpos, qvel, actions, *, xp):
        pose, velocity = self.poses(qpos), qvel[self.velocity_indices]
        docks = self.docks(mechanism, pose, velocity, xp=xp)
        busy_stations, busy_stacks = self.busy_resources(mechanism, xp=xp)
        station_dist = xp.sum((xp.asarray(self.stations)[docks.station, :2] - pose[:, :2]) ** 2, axis=-1)
        reef_dist = xp.sum((xp.asarray(self.reef)[docks.column, :2] - pose[:, :2]) ** 2, axis=-1)
        intake = grant(docks.can_intake & (actions[:, 3] > .1), docks.station, station_dist, busy_stations, xp=xp)
        score = grant(docks.can_score & (actions[:, 4] > .1), docks.column, reef_dist, busy_stacks, xp=xp)
        operation = xp.where(intake, INTAKE, xp.where(score, SCORE, mechanism.operation)).astype(xp.int32)
        score_slot = xp.maximum(docks.level, 0) * REEF_COLUMNS + docks.column
        slot = xp.where(intake, docks.station, xp.where(score, score_slot, mechanism.slot)).astype(xp.int32)
        mechanism = mechanism._replace(operation=operation, slot=slot)
        # Each committed mechanism holds only its own robot's chassis.
        drive = xp.where((operation == IDLE)[:, None], xp.clip(actions[:, :3], -1, 1), 0)
        return mechanism, drive * xp.asarray(DRIVE_SCALE, dtype=drive.dtype)

    def tick_mechanism(self, mechanism, qpos, qvel, *, xp):
        pose, velocity = self.poses(qpos), qvel[self.velocity_indices]
        mode, slot = mechanism.operation, mechanism.slot
        level, column = slot // REEF_COLUMNS, slot % REEF_COLUMNS
        station = xp.asarray(self.stations)[xp.minimum(slot, STATIONS - 1)]
        reef = xp.asarray(self.reef)[column]
        levels = open_levels(mechanism.occupied, xp=xp)
        intake_ok = ((mode == INTAKE) & (mechanism.cargo == EMPTY)
                     & aligned(station, pose, velocity, STATION_RADIUS, xp=xp))
        score_ok = ((mode == SCORE) & (mechanism.cargo != EMPTY) & (level == levels[column])
                    & aligned(reef, pose, velocity, REEF_RADIUS, xp=xp))
        elapsed = mechanism.elapsed + 1
        picked_up = intake_ok & (elapsed >= INTAKE_TICKS)
        scored = score_ok & (elapsed >= SCORE_TICKS)
        active = (intake_ok | score_ok) & ~(picked_up | scored)

        slot_ids = xp.arange(REEF_LEVELS * REEF_COLUMNS)
        new_slots = xp.any(scored[:, None] & (slot[:, None] == slot_ids), axis=0)
        occupied = mechanism.occupied | new_slots.reshape(REEF_LEVELS, REEF_COLUMNS)
        points = xp.where(scored, xp.asarray(LEVEL_POINTS, dtype=xp.int32)[level], 0)
        after = Mechanism(
            xp.where(picked_up, FROM_STATION, xp.where(scored, EMPTY, mechanism.cargo)).astype(xp.int32),
            occupied,
            xp.where(active, mode, IDLE).astype(xp.int32),
            xp.where(active, slot, 0).astype(xp.int32),
            xp.where(active, elapsed, 0).astype(xp.int32),
            mechanism.points + points,
            mechanism.pickups + picked_up.astype(xp.int32),
            mechanism.scores + scored.astype(xp.int32),
            mechanism.cycles + (scored & (mechanism.cargo == FROM_STATION)).astype(xp.int32),
            mechanism.reef_goal,
        )
        _, busy_stacks = self.busy_resources(after, xp=xp)
        goal = self.preferred_reef_columns(after, pose, open_levels(occupied, xp=xp), busy_stacks, xp=xp)
        return after._replace(reef_goal=xp.where(after.cargo != EMPTY, goal, -1).astype(xp.int32))

    def observation(self, qpos, qvel, mechanism, tick, *, targets=None, columns=None, xp):
        pose, velocity = self.poses(qpos), qvel[self.velocity_indices]
        docks = self.docks(mechanism, pose, velocity, xp=xp)
        busy_stations, busy_stacks = self.busy_resources(mechanism, xp=xp)
        stations, reef = xp.asarray(self.stations), xp.asarray(self.reef)
        levels = open_levels(mechanism.occupied, xp=xp)
        held = mechanism.cargo != EMPTY
        column = (self.preferred_reef_columns(mechanism, pose, levels, busy_stacks, xp=xp)
                  if columns is None else columns)
        if targets is None:
            targets = xp.where(held[:, None], reef[column], stations[docks.station])
        duration = xp.where(mechanism.operation == INTAKE, INTAKE_TICKS, SCORE_TICKS)

        observations = []
        for agent, robot in enumerate(self.robots):
            xy, yaw = pose[agent, :2], pose[agent, 2]
            target = targets[agent]
            waypoint = route_waypoint(xy, target, xp.asarray(self.reef_center), scoring=held[agent], xp=xp)
            bearing = wrap(target[2] - yaw, xp=xp)
            steering = qpos[robot.steer_angles] + robot.mount_angles
            # Keep the original solo features first so its driving policy can seed all three robots.
            own = xp.concatenate((
                rotate(waypoint - xy, -yaw, xp=xp) / TARGET_DISTANCE_SCALE,
                xp.stack((xp.sin(bearing), xp.cos(bearing))),
                rotate(velocity[agent, :2], -yaw, xp=xp) / DRIVE_SCALE[0],
                (velocity[agent, 2] / DRIVE_SCALE[2]).reshape(1),
                xp.sin(steering), xp.cos(steering),
                qvel[robot.wheel_dofs] / robot.max_drive_speed,
                xp.asarray([held[agent], mechanism.elapsed[agent] / duration[agent],
                            docks.can_intake[agent], docks.can_score[agent],
                            (levels[column[agent]] + 1) / REEF_LEVELS, 1 - tick / self.episode_ticks],
                           dtype=xp.float32),
            ))
            others = np.array([index for index in range(AGENTS) if index != agent])
            relative_heading = pose[others, 2] - yaw
            teammates = xp.column_stack((
                rotate(pose[others, :2] - xy, -yaw, xp=xp) / TARGET_DISTANCE_SCALE,
                rotate(velocity[others, :2] - velocity[agent, :2], -yaw, xp=xp) / DRIVE_SCALE[0],
                xp.sin(relative_heading), xp.cos(relative_heading), held[others],
                mechanism.operation[others] == INTAKE, mechanism.operation[others] == SCORE,
                held[others] & (column[others] == column[agent]),
            ))
            station_status = xp.column_stack((
                rotate(stations[:, :2] - xy, -yaw, xp=xp) / TARGET_DISTANCE_SCALE, busy_stations,
            ))
            stack_status = xp.column_stack((
                rotate(reef[:, :2] - xy, -yaw, xp=xp) / TARGET_DISTANCE_SCALE,
                (levels + 1) / REEF_LEVELS, busy_stacks,
            ))
            observations.append(xp.concatenate((own, teammates.ravel(), station_status.ravel(), stack_status.ravel())))
        return xp.stack(observations).astype(xp.float32)

    def reset(self, key: jax.Array):
        order_key, pose_key, side_key, queue_key, count_key, slots_key = jax.random.split(key, 6)
        if self.stage == "finish":
            starts = jnp.asarray(self.reef[[0, 4, 8]])
            noise = jax.random.uniform(pose_key, (AGENTS, 3), minval=-1, maxval=1) * jnp.array([.04, .04, .09])
        else:
            stations = jnp.asarray(self.stations)
            queue = jnp.where(jax.random.bernoulli(side_key), stations[0], stations[1])
            inward = jnp.array([-jnp.cos(queue[2]), -jnp.sin(queue[2])])
            tangent = jnp.array([-inward[1], inward[0]])
            lateral = jax.random.uniform(queue_key, (), minval=-1.15, maxval=1.15)
            # Leave room for the robot at the chute to load and pull away.
            queue = queue.at[:2].add(2.26 * inward + lateral * tangent)
            starts = jnp.concatenate((stations, queue[None, :]))
            noise = jax.random.uniform(pose_key, (AGENTS, 3), minval=-1, maxval=1) * jnp.array([.12, .10, .18])
        poses = jax.random.permutation(order_key, starts + noise, axis=0)
        qpos = self.initial_data.qpos.at[self.pose_indices].set(poses - self.origins)
        data = self.initial_data.replace(qpos=qpos)

        occupied = jnp.zeros((REEF_LEVELS, REEF_COLUMNS), dtype=bool)
        if self.prefill_l4:
            count = jax.random.randint(count_key, (), 0, self.prefill_l4 + 1)
            occupied = occupied.at[-1].set(jax.random.permutation(slots_key, REEF_COLUMNS) < count)
        zeros = jnp.zeros(AGENTS, dtype=jnp.int32)
        cargo = jnp.full_like(zeros, PRELOAD if self.stage == "finish" else EMPTY)
        mechanism = Mechanism(cargo, occupied, zeros, zeros, zeros, zeros, zeros, zeros, zeros, -1 + zeros)
        state = State(data, mechanism, jnp.int32(0), jnp.bool_(True), jnp.bool_(False),
                      jnp.zeros((AGENTS, AGENTS), dtype=jnp.int32))
        return state, self.observation(data.qpos, data.qvel, mechanism, state.tick, xp=jnp)

    def bumper_pairs(self, geoms, distances, *, xp):
        owners = xp.where(geoms >= 0, xp.asarray(self.bumper_owner)[xp.maximum(geoms, 0)], -1)
        lo, hi = xp.min(owners, axis=1), xp.max(owners, axis=1)
        robots = xp.arange(AGENTS)
        return xp.any((lo[:, None, None] == robots[:, None]) & (hi[:, None, None] == robots)
                      & (distances[:, None, None] <= 0), axis=0)

    def update_jams(self, age, pairs, qvel, *, xp):
        velocity = qvel[self.velocity_indices]
        slow = (xp.sum(velocity[:, :2] ** 2, axis=1) <= .12 ** 2) & (xp.abs(velocity[:, 2]) <= .25)
        return xp.where(pairs & slow[:, None] & slow[None, :], age + 1, 0)

    def finished(self, mechanism, tick, *, xp):
        return ((tick >= self.episode_ticks) | xp.all(mechanism.occupied)
                | ((self.stage == "finish") & xp.all(mechanism.scores > 0)))

    def step(self, state: State, actions: jax.Array):
        mechanism, commands = self.command(state.mechanism, state.physics.qpos, state.physics.qvel, actions, xp=jnp)

        def substep(_, carry):
            data, touched = carry
            ctrl, force = data.ctrl, data.qfrc_applied
            for agent, robot in enumerate(self.robots):
                steer, drive, chassis, wheels = robot.drive_inputs(data.qpos, data.qvel, commands[agent], xp=jnp)
                ctrl = ctrl.at[robot.steer_motors].set(steer).at[robot.drive_motors].set(drive)
                force = force.at[robot.chassis_dofs].set(chassis).at[robot.wheel_dofs].set(wheels)
            data = mjx.step(self.model, data.replace(ctrl=ctrl, qfrc_applied=force))
            contact = data._impl.contact
            return data, touched | self.bumper_pairs(contact.geom, contact.dist, xp=jnp)

        data, touched = jax.lax.fori_loop(
            0, self.substeps, substep, (state.physics, jnp.zeros((AGENTS, AGENTS), dtype=bool)),
        )
        healthy = jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.abs(data.qvel) < 500)
        mechanism = jax.lax.cond(
            healthy, lambda: self.tick_mechanism(mechanism, data.qpos, data.qvel, xp=jnp), lambda: state.mechanism,
        )
        tick = state.tick + 1
        jam_age = self.update_jams(state.jam_age, touched & healthy, data.qvel, xp=jnp)
        next_state = State(data, mechanism, tick, healthy, touched.any() & healthy, jam_age)
        obs = jnp.where(healthy, self.observation(data.qpos, data.qvel, mechanism, tick, xp=jnp), 0)
        points = jnp.sum(mechanism.points - state.mechanism.points).astype(jnp.float32)
        return next_state, obs, points, ~healthy | self.finished(mechanism, tick, xp=jnp)

    def training_step(self, state: State, actions: jax.Array, *, time_limit=None):
        next_state, obs, points, done = self.step(state, actions)
        if time_limit is not None:
            done |= next_state.tick >= time_limit
        before = self.observation(state.physics.qpos, state.physics.qvel, state.mechanism, state.tick, xp=jnp)

        def potential(observation):
            distance = jnp.minimum(jnp.linalg.norm(observation[:, :2], axis=1) * TARGET_DISTANCE_SCALE, 8)
            return -jnp.mean(DISTANCE_WEIGHT * distance + HEADING_WEIGHT * (1 - observation[:, DOCK_YAW_COS])
                             + EMPTY_OFFSET * (1 - observation[:, HAS_CORAL]))

        progress = jnp.where(done, 0, CORAL_DISCOUNT * potential(obs)) - potential(before)
        reward = jnp.where(next_state.healthy, points + progress - JAM_COST * next_state.jammed, 0)
        return next_state, obs, reward, done
