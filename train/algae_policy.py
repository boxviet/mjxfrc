"""Actor-critic network and approach prior for the algae task."""

import jax
import jax.numpy as jnp

from env.algae_env import ACTION_SIZE, DRIVE_SPEED, OBSERVATION_SIZE, TARGET_DISTANCE_SCALE
from train.policy import HIDDEN_SIZE, PolicyParams, gaussian_log_prob, init_network, load_policy, network, save_policy


def init_policy(key: jax.Array) -> PolicyParams:
    return init_network(key, OBSERVATION_SIZE, jnp.full(ACTION_SIZE, -1.7))


def actor_critic(params: PolicyParams, obs: jax.Array, *, xp=jnp) -> tuple[jax.Array, jax.Array, jax.Array]:
    mean, log_std, value = network(params, obs, xp=xp)
    # Start with a gentle approach to the closest ball. PPO learns a correction in action space.
    offset = obs[..., :2] * TARGET_DISTANCE_SCALE
    distance = xp.linalg.norm(offset, axis=-1, keepdims=True)
    direction = offset / xp.maximum(distance, 1e-6)
    ball_velocity = (obs[..., 2:4] + obs[..., 4:6]) * DRIVE_SPEED
    rolling_away = xp.maximum(0, xp.sum(ball_velocity * direction, axis=-1, keepdims=True))
    approach_speed = xp.clip(.20 + 1.7 * (distance - .60), .20, 1.2)
    speed = xp.minimum(1.6, approach_speed + rolling_away)
    translation = direction * (speed / DRIVE_SPEED)
    baseline = xp.concatenate((xp.arctanh(translation), xp.zeros_like(distance)), axis=-1)
    return baseline + mean, log_std, value


def policy_action(params: PolicyParams, obs: jax.Array, *, xp=jnp) -> jax.Array:
    """Return the deterministic bounded action for evaluation."""
    mean, _, _ = actor_critic(params, obs, xp=xp)
    return xp.tanh(mean)
