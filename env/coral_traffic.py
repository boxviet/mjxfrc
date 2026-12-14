"""Traffic decisions above the alliance's existing docking and swerve controls."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from env.coral_alliance import AGENTS, OBSERVATION_SIZE as DRIVER_OBS, STATIONS, CoralAllianceEnv, open_levels
from env.coral_alliance import State as FieldState
from env.coral_env import CORAL_DISCOUNT, DRIVE_SCALE, EMPTY, POLICY_TIMESTEP, PRELOAD
from env.coral_scene import REEF_COLUMNS, REEF_LEVELS
from eval.swerve import rotate

FACES = REEF_COLUMNS // 2
AUTO, WAIT, BACK_OUT = range(3)
FIRST_FACE = 3
FIRST_STATION = FIRST_FACE + FACES
CHOICES = FIRST_STATION + STATIONS
DECISION_TICKS = round(.5 / POLICY_TIMESTEP)
DRILL_TICKS = round(15 / POLICY_TIMESTEP)
OBSERVATION_SIZE = DRIVER_OBS + (AGENTS + 1) * (FACES + STATIONS) + 3 + CHOICES
TEAMMATES = np.array([[j for j in range(AGENTS) if j != i] for i in range(AGENTS)])


class Plan(NamedTuple):
    choice: jax.Array
    column: jax.Array
    station: jax.Array


class TrafficState(NamedTuple):
    field: FieldState
    plan: Plan
    drill: jax.Array
    started_loaded: jax.Array
    contact_ticks: jax.Array
    jam_ticks: jax.Array


def drill_complete(started_loaded, mechanism, *, xp):
    scored = xp.all(~started_loaded | (mechanism.scores > 0))
    station_drill = started_loaded.sum() == 1
    reloaded = xp.all(started_loaded | (mechanism.pickups > 0))
    return scored & (~station_drill | reloaded)


class CoralTrafficEnv:
    def __init__(self, field: CoralAllianceEnv, driver, *, drill_probability: float = 0.):
        self.field = field
        self.driver = driver
        self.drill_probability = drill_probability

    def plan(self, choice, qpos, mechanism, previous=None, *, xp):
        field = self.field
        pose = field.poses(qpos)
        levels = open_levels(mechanism.occupied, xp=xp)
        _, reserved = field.busy_resources(mechanism, xp=xp)
        if previous is not None:
            held = mechanism.cargo != EMPTY
            reef_trip = held & (previous.choice >= FIRST_FACE) & (previous.choice < FIRST_STATION)
            station_trip = ~held & (previous.choice >= FIRST_STATION)
            still_open = (levels >= 0).reshape(FACES, 2).any(axis=1)[previous.column // 2]
            keep = (choice == AUTO) & ((reef_trip & still_open) | station_trip)
            choice = xp.where(keep, previous.choice, choice)
        auto_column = field.preferred_reef_columns(mechanism, pose, levels, reserved, xp=xp)
        face = xp.clip(choice - FIRST_FACE, 0, FACES - 1)
        columns = 2 * face[:, None] + xp.arange(2)
        distances = xp.sum((xp.asarray(field.reef)[columns, :2] - pose[:, None, :2]) ** 2, axis=-1)
        ranks = xp.where(levels[columns] >= 0, levels[columns] - REEF_LEVELS * reserved[columns], -100)
        preferred = ranks == ranks.max(axis=1, keepdims=True)
        slot = xp.argmin(xp.where(preferred, distances, xp.inf), axis=1)
        column = xp.where((choice >= FIRST_FACE) & (choice < FIRST_STATION), 2 * face + slot, auto_column)
        stations = xp.asarray(field.stations)
        nearest = xp.argmin(xp.sum((stations[None, :, :2] - pose[:, None, :2]) ** 2, axis=-1), axis=1)
        station = xp.where(choice >= FIRST_STATION, choice - FIRST_STATION, nearest)
        return Plan(choice, column, station)

    def observe(self, qpos, qvel, mechanism, tick, plan, jam_age, *, xp):
        field = self.field
        own = field.observation(qpos, qvel, mechanism, tick, xp=xp)
        pose = field.poses(qpos)
        faces = xp.asarray(field.reef[:, :2].reshape(FACES, 2, 2).mean(axis=1))
        docks = xp.concatenate((faces, xp.asarray(field.stations[:, :2])))
        near = xp.sum((pose[:, None, :2] - docks) ** 2, axis=-1) < 1.05 ** 2
        held = mechanism.cargo != EMPTY
        moving_to_dock = (plan.choice != WAIT) & (plan.choice != BACK_OUT)
        resource = xp.where(held, plan.column // 2, FACES + plan.station)
        intent = (resource[:, None] == xp.arange(FACES + STATIONS)) & moving_to_dock[:, None]
        others = ~xp.eye(AGENTS, dtype=bool)
        occupied = xp.any(others[:, :, None] & near[None], axis=1)
        other_intents = intent[TEAMMATES].reshape(AGENTS, -1)
        jam = xp.maximum(jam_age.max(axis=0), jam_age.max(axis=1))
        status = xp.column_stack((plan.choice == WAIT, plan.choice == BACK_OUT, xp.minimum(jam / 50., 1.)))
        open_faces = (open_levels(mechanism.occupied, xp=xp) >= 0).reshape(FACES, 2).any(axis=-1)
        mask = xp.concatenate((xp.ones((AGENTS, 3), dtype=bool), held[:, None] & open_faces,
                               xp.broadcast_to(~held[:, None], (AGENTS, STATIONS))), axis=-1)
        return xp.concatenate((own, intent, other_intents, occupied, status, mask), axis=-1).astype(xp.float32)

    def drive(self, qpos, qvel, mechanism, tick, plan, *, xp):
        field = self.field
        pose = field.poses(qpos)
        held = mechanism.cargo != EMPTY
        reef_order = held & (plan.choice >= FIRST_FACE) & (plan.choice < FIRST_STATION)
        station_order = ~held & (plan.choice >= FIRST_STATION)
        automatic = self.plan(xp.zeros(AGENTS, dtype=xp.int32), qpos, mechanism, xp=xp)
        column = xp.where(reef_order, plan.column, automatic.column)
        station = xp.where(station_order, plan.station, automatic.station)
        target = xp.where(held[:, None], xp.asarray(field.reef)[column], xp.asarray(field.stations)[station])
        obs = field.observation(qpos, qvel, mechanism, tick, targets=target, columns=column, xp=xp)
        actions = self.driver(obs, xp=xp)
        docks = field.docks(mechanism, pose, qvel[field.velocity_indices], xp=xp)
        intake = xp.where(station_order & (station != docks.station), 0, actions[:, 3])
        score = xp.where(reef_order & (column != docks.column), 0, actions[:, 4])
        normal = xp.column_stack((actions[:, :3], intake, score))

        # Back away from the fixture along its approach line, keeping chassis heading.
        # Wait yields to approaching traffic by retreating first if already in the dock.
        fixtures = xp.concatenate((xp.asarray(field.reef), xp.asarray(field.stations)))
        distances = xp.sum((pose[:, None, :2] - fixtures[:, :2]) ** 2, axis=-1)
        closest = xp.argmin(distances, axis=1)
        target = xp.where((distances.min(axis=1) < 1.2 ** 2)[:, None], fixtures[closest], target)
        delta = pose[:, :2] - target[:, :2]
        outward = -xp.column_stack((xp.cos(target[:, 2]), xp.sin(target[:, 2])))
        clearance = xp.sum(delta * outward, axis=1)
        retreat = (plan.choice == BACK_OUT) | ((plan.choice == WAIT) & (clearance < .95)
                                              & (xp.sum(delta ** 2, axis=1) < 1.2 ** 2))
        velocity = rotate(.8 * retreat[:, None] * outward, -pose[:, 2:3], xp=xp) / DRIVE_SCALE[0]
        yield_action = xp.column_stack((velocity, xp.zeros((AGENTS, 3))))
        yielding = (plan.choice == WAIT) | (plan.choice == BACK_OUT)
        return xp.where(yielding[:, None], yield_action, normal).astype(xp.float32)

    def reset(self, key, *, drill_variant=None):
        field, _ = self.field.reset(key)
        drill = jnp.bool_(False)
        if self.drill_probability or drill_variant is not None:
            drill_key, scenario_key, offset_key, order_key = jax.random.split(jax.random.fold_in(key, 42), 4)
            drill = jax.random.bernoulli(drill_key, float(self.drill_probability))
            variant = jax.random.randint(scenario_key, (), 0, 6)
            if drill_variant is not None:
                drill, variant = jnp.bool_(True), jnp.int32(drill_variant)
            stations = jnp.asarray(self.field.stations)
            side = variant % 2
            at_station = variant >= 4
            reef_dock = jnp.asarray(self.field.reef)[jnp.array([4, 6, 7, 9])[variant % 4]]
            dock = jnp.where(at_station, stations[side], reef_dock)
            outward = -jnp.array([jnp.cos(dock[2]), jnp.sin(dock[2])])
            tangent = jnp.array([-outward[1], outward[0]])
            noise = jax.random.uniform(offset_key, (2, 2), minval=-1, maxval=1)
            depth = jnp.where(at_station, jnp.array([.07, 1.48]), jnp.array([.40, 1.72]))
            xy = dock[:2] + (depth + .11 * noise[:, 0])[:, None] * outward + (.13 * noise[:, 1])[:, None] * tangent
            pair = jnp.column_stack((xy, dock[2] + .15 * noise[:, 1]))
            starts = jnp.concatenate((pair, stations[1 - side][None]))
            cargo = jnp.array([PRELOAD, jnp.where(at_station, EMPTY, PRELOAD), EMPTY], dtype=jnp.int32)
            order = jax.random.permutation(order_key, AGENTS)
            pos = field.physics.qpos.at[self.field.pose_indices].set(starts[order] - self.field.origins)
            physics = field.physics.replace(qpos=jnp.where(drill, pos, field.physics.qpos))
            mechanism = field.mechanism._replace(cargo=jnp.where(drill, cargo[order], field.mechanism.cargo),
                                                 occupied=field.mechanism.occupied & ~drill)
            field = field._replace(physics=physics, mechanism=mechanism)

        plan = self.plan(jnp.zeros(AGENTS, dtype=jnp.int32), field.physics.qpos, field.mechanism, xp=jnp)
        obs = self.observe(field.physics.qpos, field.physics.qvel, field.mechanism, field.tick, plan, field.jam_age, xp=jnp)
        return TrafficState(field, plan, drill, field.mechanism.cargo != EMPTY, jnp.int32(0), jnp.int32(0)), obs

    def training_step(self, state, choice):
        field = state.field
        plan = self.plan(choice, field.physics.qpos, field.mechanism, state.plan, xp=jnp)
        time_limit = jnp.where(state.drill, DRILL_TICKS, self.field.episode_ticks)

        def advance(i, carry):
            def step(carry):
                frame, reward, _, contacts, jams = carry
                action = self.drive(frame.physics.qpos, frame.physics.qvel, frame.mechanism, frame.tick, plan, xp=jnp)
                frame, _, gained, done = self.field.training_step(frame, action, time_limit=time_limit)
                done |= state.drill & drill_complete(state.started_loaded, frame.mechanism, xp=jnp)
                return (frame, reward + CORAL_DISCOUNT ** i * gained, done,
                        contacts + frame.bumper_contact, jams + frame.jammed)

            return jax.lax.cond(carry[2], lambda: carry, lambda: step(carry))

        field, reward, done, contact_ticks, jam_ticks = jax.lax.fori_loop(
            0, DECISION_TICKS, advance, (field, jnp.float32(0), jnp.bool_(False), jnp.int32(0), jnp.int32(0)),
        )
        obs = self.observe(field.physics.qpos, field.physics.qvel, field.mechanism, field.tick, plan, field.jam_age, xp=jnp)
        updated = state._replace(field=field, plan=plan, contact_ticks=contact_ticks, jam_ticks=jam_ticks)
        return updated, jnp.where(field.healthy, obs, 0), reward, done
