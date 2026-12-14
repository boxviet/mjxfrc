"""Dock reservations and collision-aware driving for the coral alliance."""

from typing import NamedTuple

import jax
import numpy as np

from env.coral_alliance import AGENTS, STATIONS, open_levels
from env.coral_env import DRIVE_SCALE, EMPTY, IDLE, route_waypoint
from env.coral_scene import REEF_COLUMNS, REEF_LEVELS
from eval.swerve import rotate, wrap

DOCKS = REEF_COLUMNS + STATIONS
CLEARANCE = 1.12
HORIZON = .7
HEADING_OFFSETS = np.deg2rad([0, -25, 25, -50, 50, -75, 75, -110, 110, -155, 155])
SPEEDS = np.array([1., .5, 0.])


class Reservations(NamedTuple):
    targets: jax.Array
    departing: jax.Array
    previous_cargo: jax.Array


class TeamRouting:
    def __init__(self, env):
        self.env = env
        self.docks = np.concatenate((env.reef, env.stations))
        self.outward = -np.column_stack((np.cos(self.docks[:, 2]), np.sin(self.docks[:, 2])))
        self.departure_points = self.docks[:, :2] + 1.40 * self.outward
        separation = self.docks[:, None, :2] - self.docks[None, :, :2]
        self.conflicting_docks = np.linalg.norm(separation, axis=-1) < CLEARANCE

    def reset(self, *, xp):
        empty = xp.full(AGENTS, -1, dtype=xp.int32)
        return Reservations(empty, empty, xp.full(AGENTS, EMPTY, dtype=xp.int32))

    def release(self, reservations, pose, mechanism, levels, *, xp):
        targets, departing, cargo = reservations
        depart = (targets >= 0) & (mechanism.cargo != cargo)
        departing = xp.where(depart, targets, departing)
        idx = xp.maximum(departing, 0)
        clearance = xp.sum((pose[:, :2] - xp.asarray(self.docks)[idx, :2])
                           * xp.asarray(self.outward)[idx], axis=1)
        departing = xp.where(clearance >= 1.27, -1, departing)
        full = (targets >= 0) & (targets < REEF_COLUMNS) & (levels[xp.clip(targets, 0, REEF_COLUMNS - 1)] < 0)
        return Reservations(xp.where(depart | full, -1, targets), departing, mechanism.cargo)

    def available(self, targets, departing, levels, *, xp):
        reserved = xp.concatenate((targets, departing))
        conflicts = xp.asarray(self.conflicting_docks)[:, xp.maximum(reserved, 0)]
        free = ~(conflicts & (reserved >= 0)).any(axis=1)
        return free & xp.concatenate((levels >= 0, xp.ones(STATIONS, dtype=bool)))

    def allocate(self, reservations, pose, mechanism, requests, *, xp):
        levels = open_levels(mechanism.occupied, xp=xp)
        updated = self.release(reservations, pose, mechanism, levels, xp=xp)
        pending = (updated.targets < 0) & (updated.departing < 0)
        if xp is np and not pending.any():
            return updated

        def assign(targets):
            index = xp.arange(DOCKS)
            held = mechanism.cargo != EMPTY
            distance = xp.linalg.norm(pose[:, None, :2] - xp.asarray(self.docks)[None, :, :2], axis=-1)
            requested = requests[:, None] == index
            l4 = xp.concatenate((levels == REEF_LEVELS - 1, xp.zeros(STATIONS, dtype=bool)))

            def assign_one(_, targets):
                free = self.available(targets, updated.departing, levels, xp=xp)
                waiting = pending & (targets < 0)
                allowed = waiting[:, None] & free & (held[:, None] == (index < REEF_COLUMNS))
                lower_rungs = (index < REEF_COLUMNS) & ~l4
                cost = distance - 12. * requested + 20. * (lower_rungs & (free & l4).any())
                winner = xp.argmin(xp.where(allowed, cost, xp.inf))
                return xp.where(allowed.any() & (xp.arange(AGENTS) == winner // DOCKS),
                                winner % DOCKS, targets).astype(xp.int32)

            if xp is np:
                for i in range(AGENTS):
                    targets = assign_one(i, targets)
                return targets
            return jax.lax.fori_loop(0, AGENTS, assign_one, targets)

        if xp is np:
            targets = assign(updated.targets)
        else:
            targets = jax.lax.cond(pending.any(), assign, lambda targets: targets, updated.targets)
        return updated._replace(targets=targets)

    def avoid_contacts(self, position, speed, desired, priorities, *, xp):
        indices = xp.arange(AGENTS)

        def steer(i, planned):
            agent = priorities[i]
            offset = position[agent] - position
            candidates = (rotate(desired[agent], xp.asarray(HEADING_OFFSETS)[:, None], xp=xp)[:, None, :]
                          * xp.asarray(SPEEDS)[None, :, None]).reshape(-1, 2)
            relative = candidates[:, None, :] - planned
            time = xp.clip(-xp.sum(offset * relative, axis=-1)
                           / xp.maximum(xp.sum(relative ** 2, axis=-1), 1e-8), 0, HORIZON)
            minimum = xp.linalg.norm(offset + time[..., None] * relative, axis=-1)
            clearance = xp.minimum(xp.linalg.norm(offset, axis=-1) - .015, CLEARANCE)
            future = position[agent] + HORIZON * candidates
            wall = (future[:, 0] >= .62) & (future[:, 1] >= .62) & (future[:, 1] <= 7.43)
            reef_range = xp.linalg.norm(future - xp.asarray(self.env.reef_center), axis=1)
            reef = reef_range >= xp.minimum(1.45, xp.linalg.norm(position[agent] - self.env.reef_center) - .01)
            safe = ((minimum >= clearance) | (indices == agent)).all(axis=1) & wall & reef
            loss = xp.sum((candidates - desired[agent]) ** 2, axis=-1)
            selected = xp.where(safe.any(), candidates[xp.argmin(xp.where(safe, loss, xp.inf))], 0.)
            return xp.where((indices == agent)[:, None], selected, planned)

        if xp is np:
            for i in range(AGENTS):
                speed = steer(i, speed)
            return speed
        return jax.lax.fori_loop(0, AGENTS, steer, speed)

    def drive(self, reservations, pose, velocity, mechanism, *, xp):
        target, departing, _ = reservations
        docks = self.env.docks(mechanism, pose, velocity, xp=xp)
        dock = xp.asarray(self.docks)[xp.maximum(target, 0)]
        exit_dock = xp.asarray(self.docks)[xp.maximum(departing, 0)]
        position = pose[:, :2]
        center = xp.asarray(self.env.reef_center)
        idle = mechanism.operation == IDLE
        routing = [route_waypoint(position[i], dock[i], center, scoring=target[i] < REEF_COLUMNS, xp=xp)
                   for i in range(AGENTS)]
        waypoint = xp.where((target >= 0)[:, None], xp.stack(routing), xp.asarray([1.65, 4.03]))
        waypoint = xp.where((departing >= 0)[:, None], xp.asarray(self.departure_points)[xp.maximum(departing, 0)],
                            waypoint)
        heading = xp.where(target >= 0, dock[:, 2], pose[:, 2])
        heading = xp.where(departing >= 0, exit_dock[:, 2], heading)
        priority = xp.where(target >= 0, xp.linalg.norm(dock[:, :2] - position, axis=1), 20.)
        priority = xp.where(idle, xp.where(departing >= 0, -5., priority), -10.)
        offset = xp.where(idle[:, None], waypoint - position, 0.)
        desired = offset * xp.minimum(2.4, 1.65 / xp.maximum(xp.linalg.norm(offset, axis=1), 1e-6))[:, None]
        rotation = xp.where(idle, xp.clip(2.4 * wrap(heading - pose[:, 2], xp=xp), -1.7, 1.7), 0.)
        intake = (target == REEF_COLUMNS + docks.station) & docks.can_intake
        score = (target == docks.column) & docks.can_score
        world = self.avoid_contacts(position, velocity[:, :2], desired, xp.argsort(priority), xp=xp)
        return xp.column_stack((rotate(world, -pose[:, 2:3], xp=xp) / DRIVE_SCALE[0],
                                rotation / DRIVE_SCALE[2], intake, score))
