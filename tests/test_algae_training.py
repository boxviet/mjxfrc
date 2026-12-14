from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from env.algae_env import AlgaeEnv, OBSERVATION_SIZE
from train.algae_policy import init_policy, load_policy, save_policy
from train.ppo_algae import Batch, ppo_loss


class AlgaeTrainingTest(unittest.TestCase):
    def test_extreme_ppo_ratios_keep_loss_and_gradients_finite(self):
        params = init_policy(jax.random.key(0))
        batch = Batch(jnp.ones((2, OBSERVATION_SIZE)), jnp.zeros((2, 3)), jnp.array([-1e5, 1e5]),
                      jnp.array([-1., 1.]), jnp.ones(2))
        loss, gradients = jax.value_and_grad(ppo_loss)(params, batch)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(gradient).all() for gradient in gradients))

    def test_rejecting_bad_weights_preserves_the_checkpoint(self):
        params = init_policy(jax.random.key(0))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            save_policy(path, params)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                save_policy(path, params._replace(log_std=jnp.full(3, jnp.nan)))
            self.assertEqual(path.read_bytes(), before)
            np.testing.assert_array_equal(load_policy(path).log_std, params.log_std)

    def test_nonfinite_physics_terminates_with_finite_training_data(self):
        env = AlgaeEnv()
        state, _ = env.reset(jax.random.key(0))
        velocity = state.physics.qvel.at[env.robot.chassis_dofs[0]].set(jnp.nan)
        state = state._replace(physics=state.physics.replace(qvel=velocity))
        result, obs, reward, done = jax.jit(env.step)(state, jnp.zeros(3))
        self.assertTrue(done)
        self.assertFalse(result.healthy)
        self.assertTrue(np.isfinite(obs).all())
        self.assertEqual(float(reward), 0)
