"""One trainable actor-critic per alliance robot."""

import jax
import jax.numpy as jnp

from env.coral_alliance import AGENTS, OBSERVATION_SIZE
from env.coral_env import OBSERVATION_SIZE as SOLO_OBSERVATION_SIZE
from train.policy import PolicyParams, init_network, network


def init_policy(key: jax.Array) -> PolicyParams:
    log_std = jnp.array([-2.3, -2.3, -2.3, -.65, -.65])
    params = [init_network(k, OBSERVATION_SIZE, log_std) for k in jax.random.split(key, AGENTS)]
    return jax.tree.map(lambda *agents: jnp.stack(agents), *params)


def warm_start(weights: PolicyParams, expected: PolicyParams) -> PolicyParams:
    if weights.input_weights.shape == (SOLO_OBSERVATION_SIZE, expected.input_weights.shape[-1]):
        padded = jnp.pad(weights.input_weights, ((0, OBSERVATION_SIZE - SOLO_OBSERVATION_SIZE), (0, 0)))
        weights = weights._replace(input_weights=padded)
        weights = jax.tree.map(lambda x: jnp.stack([x] * AGENTS), weights)
    if any(value.shape != template.shape for value, template in zip(weights, expected)):
        raise ValueError("expected a solo coral checkpoint or a three-robot alliance checkpoint")
    return weights


def actor_critic(params: PolicyParams, obs: jax.Array, *, xp=jnp):
    outputs = [
        network(PolicyParams(*(value[agent] for value in params)), obs[..., agent, :], xp=xp)
        for agent in range(AGENTS)
    ]
    means, log_stds, values = zip(*outputs)
    return xp.stack(means, axis=-2), xp.stack(log_stds, axis=-2), xp.stack(values, axis=-1)
