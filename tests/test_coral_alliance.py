import unittest

import jax
import jax.numpy as jnp
import numpy as np

from env.coral_alliance import AGENTS, JAM_GRACE_TICKS, OBSERVATION_SIZE, CoralAllianceEnv
from env.coral_env import EMPTY, FROM_STATION, IDLE, INTAKE, INTAKE_TICKS, SCORE, SCORE_TICKS
from env.coral_scene import REEF_COLUMNS
from env.coral_team import TeamRouting
from env.coral_traffic import AUTO, BACK_OUT, CHOICES, FIRST_FACE, FIRST_STATION, CoralTrafficEnv
from env.coral_traffic import OBSERVATION_SIZE as TRAFFIC_OBSERVATION_SIZE
from train.ppo_alliance import summarize, task_metrics
from train.ppo_team import ACTIONS, TeamEnv


class CoralAllianceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = CoralAllianceEnv()
        cls.step = staticmethod(jax.jit(cls.env.step))

    def positions(self, poses):
        qpos = np.array(self.env.initial_data.qpos)
        qpos[self.env.pose_indices] = poses - self.env.origins
        return qpos

    def test_station_serializes_requests_and_loads_only_its_owner(self):
        env = self.env
        state, obs = env.reset(jax.random.key(0))
        self.assertEqual(obs.shape, (AGENTS, OBSERVATION_SIZE))
        mechanism = jax.device_get(state.mechanism)
        # Deliberately overlap two legal poses to isolate the resource lock from physics.
        poses = env.stations[[0, 0, 1]].copy()
        poses[1, 0] += .05
        qpos = self.positions(poses)
        qvel = np.zeros(env.cpu_model.nv)
        actions = np.tile([0., 0., 0., 1., 0.], (AGENTS, 1))

        mechanism, _ = env.command(mechanism, qpos, qvel, actions, xp=np)
        np.testing.assert_array_equal(mechanism.operation, [INTAKE, IDLE, INTAKE])
        for _ in range(INTAKE_TICKS - 1):
            mechanism = env.tick_mechanism(mechanism, qpos, qvel, xp=np)
        np.testing.assert_array_equal(mechanism.cargo, [EMPTY, EMPTY, EMPTY])
        mechanism, _ = env.command(mechanism, qpos, qvel, actions, xp=np)
        self.assertEqual(mechanism.operation[1], IDLE)

        mechanism = env.tick_mechanism(mechanism, qpos, qvel, xp=np)
        np.testing.assert_array_equal(mechanism.cargo, [FROM_STATION, EMPTY, FROM_STATION])
        mechanism, _ = env.command(mechanism, qpos, qvel, actions, xp=np)
        np.testing.assert_array_equal(mechanism.operation, [IDLE, INTAKE, IDLE])

        qpos[env.pose_indices[1, 0]] += .5
        mechanism = env.tick_mechanism(mechanism, qpos, qvel, xp=np)
        self.assertEqual(mechanism.operation[1], IDLE)
        self.assertEqual(mechanism.elapsed[1], 0)
        self.assertEqual(mechanism.cargo[1], EMPTY)

    def test_one_stack_accepts_l4_l3_l2_even_with_other_l4_slots_open(self):
        env = self.env
        state, _ = env.reset(jax.random.key(1))
        mechanism = jax.device_get(state.mechanism)._replace(cargo=np.full(AGENTS, FROM_STATION, dtype=np.int32))
        poses = env.reef[[0, 0, 0]].copy()
        poses[:, 0] += [0, .05, .1]
        qpos = self.positions(poses)
        qvel = np.zeros(env.cpu_model.nv)
        actions = np.tile([0., 0., 0., 0., 1.], (AGENTS, 1))

        for agent, level in enumerate((3, 2, 1)):
            mechanism, _ = env.command(mechanism, qpos, qvel, actions, xp=np)
            np.testing.assert_array_equal(np.flatnonzero(mechanism.operation == SCORE), [agent])
            self.assertEqual(mechanism.slot[agent] // REEF_COLUMNS, level)
            for _ in range(SCORE_TICKS - 1):
                mechanism = env.tick_mechanism(mechanism, qpos, qvel, xp=np)
            self.assertFalse(mechanism.occupied[level, 0])
            # Requests that arrived after the current score started must wait too.
            mechanism, _ = env.command(mechanism, qpos, qvel, actions, xp=np)
            self.assertEqual(np.sum(mechanism.operation == SCORE), 1)
            mechanism = env.tick_mechanism(mechanism, qpos, qvel, xp=np)
            self.assertTrue(mechanism.occupied[level, 0])
            self.assertEqual(mechanism.cargo[agent], EMPTY)

        np.testing.assert_array_equal(mechanism.cycles, [1, 1, 1])
        np.testing.assert_array_equal(mechanism.points, [5, 4, 3])
        self.assertFalse(mechanism.occupied[3, 1:].any())

    def test_reef_guidance_prioritizes_unreserved_l4_then_resumes_stack_scoring(self):
        env = self.env
        state, _ = env.reset(jax.random.key(3))
        mechanism = jax.device_get(state.mechanism)
        occupied = mechanism.occupied.copy()
        occupied[-1] = True
        occupied[-1, [1, 2]] = False
        mechanism = mechanism._replace(
            occupied=occupied,
            cargo=np.array([FROM_STATION, FROM_STATION, EMPTY]),
            operation=np.array([IDLE, SCORE, IDLE]),
            slot=np.array([0, 3 * REEF_COLUMNS + 1, 0]),
            reef_goal=np.array([0, 1, -1]),
        )
        poses = np.vstack((env.reef[[0, 1]], env.stations[0]))
        qpos = self.positions(poses)
        qvel = np.zeros(env.cpu_model.nv)

        # Robot 0 can still score L3 at its dock, but gets a route to the unclaimed L4.
        docks = env.docks(mechanism, poses, qvel[env.velocity_indices], xp=np)
        self.assertTrue(docks.can_score[0])
        self.assertEqual(docks.level[0], 2)
        mechanism = env.tick_mechanism(mechanism, qpos, qvel, xp=np)
        np.testing.assert_array_equal(mechanism.reef_goal, [2, 1, -1])

        # Once the top row is full, the current route can continue to L3.
        occupied = mechanism.occupied.copy()
        occupied[-1] = True
        mechanism = env.tick_mechanism(mechanism._replace(occupied=occupied), qpos, qvel, xp=np)
        self.assertEqual(mechanism.reef_goal[0], 2)
        occupied[:, 2] = True
        mechanism = env.tick_mechanism(mechanism._replace(occupied=occupied), qpos, qvel, xp=np)
        self.assertEqual(mechanism.reef_goal[0], 0)

    def test_mjx_bumpers_transfer_force_between_robots(self):
        env = self.env
        state, _ = env.reset(jax.random.key(2))
        qpos = jnp.asarray(self.positions(np.array([[6.3, 1.5, 0], [7.75, 1.5, 0], [6.5, 6.5, 0]])))
        state = state._replace(physics=state.physics.replace(qpos=qpos))
        drive = jnp.zeros((AGENTS, 5)).at[0, 0].set(.9)
        contact_seen = False
        for _ in range(64):
            state, _, _, _ = self.step(state, drive)
            contact_seen |= bool(state.bumper_contact)

        final = np.asarray(env.poses(state.physics.qpos))
        self.assertTrue(contact_seen)
        self.assertTrue(bool(state.healthy))
        self.assertGreater(final[1, 0], 7.90)
        self.assertGreater(final[1, 0] - final[0, 0], .76)

    def test_jam_requires_the_same_slow_pair_for_half_a_second(self):
        env = self.env
        velocity = np.zeros(env.cpu_model.nv)
        pairs = np.zeros((AGENTS, AGENTS), dtype=bool)
        pairs[0, 1] = True
        age = pairs.astype(np.int32) * (JAM_GRACE_TICKS - 2)
        age = env.update_jams(age, pairs, velocity, xp=np)
        self.assertLess(age.max(), JAM_GRACE_TICKS)
        age = env.update_jams(age, pairs, velocity, xp=np)
        self.assertEqual(age[0, 1], JAM_GRACE_TICKS)
        pairs[1, 2] = True
        velocity[env.velocity_indices[0, 0]] = .5
        age = env.update_jams(age, pairs, velocity, xp=np)
        self.assertEqual(age[0, 1], 0)
        self.assertEqual(age[1, 2], 1)

    def test_ppo_counts_jam_ticks_across_environments_and_rollout_steps(self):
        state, _ = self.env.reset(jax.random.key(0))
        state = state._replace(physics=None)
        trajectory = jax.tree.map(lambda value: jnp.broadcast_to(value, (2, 3, *value.shape)), state)
        jam_age = trajectory.jam_age.at[0, 0, 0, 1].set(JAM_GRACE_TICKS)
        jam_age = jam_age.at[0, 1, 0, 1].set(JAM_GRACE_TICKS)
        jam_age = jam_age.at[1, 0, 0, 1].set(JAM_GRACE_TICKS - 1)
        jam_age = jam_age.at[1, 2, 1, 2].set(JAM_GRACE_TICKS)
        current = trajectory._replace(jam_age=jam_age)
        values = jax.vmap(task_metrics, in_axes=(0, 0, None))(trajectory, current, None)
        np.testing.assert_array_equal(values[-1], [[True, True, False], [False, False, True]])
        self.assertEqual(int(summarize(values, 0., True).jam_ticks), 3)

    def test_team_control_reserves_chute_until_the_loaded_robot_clears_it(self):
        env = self.env
        state, _ = env.reset(jax.random.key(0))
        mechanism = jax.device_get(state.mechanism)._replace(cargo=np.array([FROM_STATION, EMPTY, EMPTY]))
        routing = TeamRouting(env)
        initial = routing.reset(xp=np)._replace(targets=np.array([REEF_COLUMNS, -1, REEF_COLUMNS + 1]))
        pose = np.vstack((env.stations[0], [1.65, 4.03, 0.], env.stations[1]))
        requests = np.full(AGENTS, REEF_COLUMNS)

        reservations = routing.allocate(initial, pose, mechanism, requests, xp=np)
        self.assertEqual(reservations.departing[0], REEF_COLUMNS)
        self.assertEqual(reservations.targets[1], -1)

        pose[0, :2] = routing.departure_points[REEF_COLUMNS]
        result = routing.allocate(reservations, pose, mechanism, requests, xp=np)
        self.assertEqual(result.departing[0], -1)
        self.assertEqual(result.targets[1], REEF_COLUMNS)
        allocate = jax.jit(lambda r, pose, mechanism, requests: routing.allocate(r, pose, mechanism, requests, xp=jnp))
        compiled = allocate(reservations, pose, mechanism, requests)
        np.testing.assert_array_equal(compiled.targets, result.targets)
        np.testing.assert_array_equal(compiled.departing, result.departing)

    def test_team_ppo_can_request_an_open_l4_and_keeps_trips_committed(self):
        env = self.env
        state, _ = env.reset(jax.random.key(0))
        mechanism = jax.device_get(state.mechanism)._replace(cargo=np.array([FROM_STATION, EMPTY, EMPTY]))
        occupied = mechanism.occupied.copy()
        occupied[-1, 5] = True
        mechanism = mechanism._replace(occupied=occupied)
        team = TeamEnv(env)
        routing = team.routing
        initial = routing.reset(xp=np)._replace(targets=np.array([-1, REEF_COLUMNS, REEF_COLUMNS + 1]))
        poses = np.vstack((env.reef[6], env.stations))
        qpos, qvel = self.positions(poses), np.zeros(env.cpu_model.nv)
        options = team.observe(qpos, qvel, mechanism, 0, initial, xp=np)[:, -ACTIONS:]
        self.assertTrue(options[0, 4 + 1])
        self.assertFalse(options[0, 5 + 1])
        self.assertFalse(options[1:, 1:].any())
        assigned = routing.allocate(initial, poses, mechanism, np.array([4, -1, -1]), xp=np)
        self.assertEqual(assigned.targets[0], 4)
        continued = routing.allocate(assigned, poses, mechanism, np.array([6, -1, -1]), xp=np)
        np.testing.assert_array_equal(continued.targets, assigned.targets)

    def test_traffic_drills_and_persistent_target_choices(self):
        env = self.env
        traffic = CoralTrafficEnv(env, lambda obs, *, xp: xp.zeros((AGENTS, 5)), drill_probability=1)
        field, obs = traffic.reset(jax.random.key(3), drill_variant=0)
        self.assertTrue(field.drill)
        self.assertEqual(obs.shape, (AGENTS, TRAFFIC_OBSERVATION_SIZE))
        field = jax.device_get(field)
        qpos, qvel, mechanism = field.field.physics.qpos, field.field.physics.qvel, field.field.mechanism
        held = mechanism.cargo != EMPTY
        self.assertEqual(held.sum(), 2)
        self.assertTrue(np.asarray(obs)[held, -CHOICES + FIRST_FACE].all())
        self.assertFalse(np.asarray(obs)[held, -2:].any())
        choices = np.where(held, FIRST_FACE + 2, FIRST_STATION + 1)
        plan = traffic.plan(choices, qpos, mechanism, xp=np)
        np.testing.assert_array_equal(plan.column[held] // 2, [2, 2])
        np.testing.assert_array_equal(plan.station[~held], [1])
        continued = traffic.plan(np.full(AGENTS, AUTO), qpos, mechanism, plan, xp=np)
        np.testing.assert_array_equal(continued.choice, choices)
        retreat = traffic.plan(np.full(AGENTS, BACK_OUT), qpos, mechanism, continued, xp=np)
        actions = traffic.drive(qpos, qvel, mechanism, 0, retreat, xp=np)
        self.assertTrue((np.linalg.norm(actions[:, :2], axis=-1) > 0).all())
        self.assertFalse(actions[:, 3:].any())
        station, _ = traffic.reset(jax.random.key(3), drill_variant=4)
        self.assertEqual(int((station.field.mechanism.cargo != EMPTY).sum()), 1)
