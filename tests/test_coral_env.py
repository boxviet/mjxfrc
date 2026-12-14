import unittest

import jax
import jax.numpy as jnp
import numpy as np

from env.coral_env import (
    EMPTY, FROM_STATION, IDLE, INTAKE_TICKS, LEVEL_POINTS, OBSERVATION_SIZE,
    SCORE_TICKS, CoralEnv, route_waypoint,
)


class CoralEnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = CoralEnv()
        cls.step = staticmethod(jax.jit(cls.env.step))

    def at_dock(self, state, dock):
        pose = jnp.asarray(dock).at[:2].add(-self.env.origin)
        data = state.physics.replace(qpos=state.physics.qpos.at[self.env.robot.pose].set(pose),
                                     qvel=jnp.zeros_like(state.physics.qvel))
        return state._replace(physics=data)

    def test_station_pickup_and_l4_score_pay_out_once_at_exact_thresholds(self):
        state, obs = self.env.reset(jax.random.key(0))
        self.assertEqual(obs.shape, (OBSERVATION_SIZE,))
        state = self.at_dock(state, self.env.stations[0])
        state, _, reward, _ = self.step(state, jnp.array([0., 0., 0., 1., 0.]))
        for _ in range(INTAKE_TICKS - 2):
            state, _, reward, _ = self.step(state, jnp.zeros(5))
        self.assertEqual(int(state.mechanism.cargo), EMPTY)
        self.assertEqual(float(reward), 0)
        state, _, reward, _ = self.step(state, jnp.zeros(5))
        self.assertEqual(int(state.mechanism.cargo), FROM_STATION)
        self.assertEqual(int(state.mechanism.pickups), 1)
        self.assertGreaterEqual(int(state.mechanism.reef_goal), 0)
        self.assertEqual(float(reward), 0)

        state = self.at_dock(state, self.env.reef[0])
        state, _, reward, _ = self.step(state, jnp.array([0., 0., 0., 0., 1.]))
        for _ in range(SCORE_TICKS - 2):
            state, _, reward, _ = self.step(state, jnp.zeros(5))
        self.assertEqual(int(state.mechanism.cargo), FROM_STATION)
        self.assertEqual(float(reward), 0)
        state, _, reward, _ = self.step(state, jnp.zeros(5))
        self.assertEqual(float(reward), LEVEL_POINTS[3])
        self.assertTrue(state.mechanism.occupied[3, 0])
        self.assertEqual(int(state.mechanism.cargo), EMPTY)
        self.assertEqual(int(state.mechanism.cycles), 1)
        self.assertEqual(int(state.mechanism.reef_goal), -1)
        state, _, reward, _ = self.step(state, jnp.array([0., 0., 0., 0., 1.]))
        self.assertEqual(float(reward), 0)
        self.assertEqual(int(state.mechanism.points), LEVEL_POINTS[3])

    def test_cancel_if_displaced_and_no_pickup_at_reef(self):
        state, _ = self.env.reset(jax.random.key(1))
        intake = jnp.array([0., 0., 0., 1., 0.])
        state = self.at_dock(state, self.env.stations[1])
        state, _, _, _ = self.step(state, intake)
        self.assertEqual(int(state.mechanism.elapsed), 1)
        state = self.at_dock(state, self.env.reef[1])
        state, _, _, _ = self.step(state, intake)
        self.assertEqual(int(state.mechanism.operation), IDLE)
        self.assertEqual(int(state.mechanism.elapsed), 0)
        self.assertEqual(int(state.mechanism.cargo), EMPTY)

    def test_occupied_column_cannot_score_below_open_l4_elsewhere(self):
        state, _ = self.env.reset(jax.random.key(2))
        occupied = np.zeros((4, 12), dtype=bool)
        occupied[3, 0] = True
        mechanism = jax.device_get(state.mechanism)._replace(cargo=np.int32(FROM_STATION), occupied=occupied)
        action = np.array([0., 0., 0., 0., 1.])
        pose = self.at_dock(state, self.env.reef[0]).physics.qpos
        qvel = np.zeros(self.env.cpu_model.nv)
        blocked, _ = self.env.command(mechanism, np.asarray(pose), qvel, action, xp=np)
        self.assertEqual(int(blocked.operation), IDLE)
        occupied[3] = True
        started, _ = self.env.command(mechanism, np.asarray(pose), qvel, action, xp=np)
        self.assertEqual(int(started.slot // 12), 2)
        self.assertNotEqual(int(started.operation), IDLE)
        for _ in range(SCORE_TICKS):
            started = self.env.tick_mechanism(started, np.asarray(pose), qvel, xp=np)
        self.assertTrue(started.occupied[2, 0])
        self.assertEqual(int(started.points), LEVEL_POINTS[2])

    def test_moving_or_misaligned_robot_cannot_start(self):
        state, _ = self.env.reset(jax.random.key(3))
        docked = self.at_dock(state, self.env.stations[0])
        action = np.array([.5, 0., 0., 1., 0.])
        pose = np.asarray(docked.physics.qpos)
        mechanism = jax.device_get(docked.mechanism)
        speed = np.zeros(self.env.cpu_model.nv)
        speed[self.env.robot.chassis_dofs[0]] = 1
        self.assertEqual(int(self.env.command(mechanism, pose, speed, action, xp=np)[0].operation), IDLE)
        wrong_yaw = pose.copy()
        wrong_yaw[self.env.robot.pose[2]] += np.pi
        self.assertEqual(int(self.env.command(mechanism, wrong_yaw, speed * 0, action, xp=np)[0].operation), IDLE)

    def test_waypoint_bypasses_the_reef_and_finishes_at_the_dock(self):
        center = self.env.reef_center
        dock = self.env.reef[0]
        across_reef = center + np.array([-2.5, 0.])
        waypoint = route_waypoint(across_reef, dock, center, scoring=True, xp=np)
        self.assertLess(waypoint[0], center[0])
        self.assertGreater(abs(waypoint[1] - center[1]), .5)
        in_front = dock[:2] + np.array([.5, 0.])
        np.testing.assert_allclose(route_waypoint(in_front, dock, center, scoring=True, xp=np), dock[:2])

    def test_prefills_vary_available_slots_without_awarding_points(self):
        env = CoralEnv(prefill_l4=12)
        states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.key(0), 12))
        occupied = np.asarray(states.mechanism.occupied)
        self.assertFalse(occupied[:, :3].any())
        self.assertGreater(len(np.unique(occupied[:, 3], axis=0)), 1)
        self.assertFalse(np.asarray(states.mechanism.points).any())
