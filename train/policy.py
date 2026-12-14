"""Shared actor-critic network and checkpoint format."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

HIDDEN_SIZE = 64


class PolicyParams(NamedTuple):
    input_weights: jax.Array
    input_bias: jax.Array
    hidden_weights: jax.Array
    hidden_bias: jax.Array
    actor_weights: jax.Array
    actor_bias: jax.Array
    critic_weights: jax.Array
    critic_bias: jax.Array
    log_std: jax.Array


def init_network(key: jax.Array, observations: int, log_std: jax.Array) -> PolicyParams:
    first, second, actor, critic = jax.random.split(key, 4)
    init = jax.nn.initializers.orthogonal
    actions = len(log_std)
    return PolicyParams(
        init(np.sqrt(2))(first, (observations, HIDDEN_SIZE), jnp.float32),
        jnp.zeros(HIDDEN_SIZE),
        init(np.sqrt(2))(second, (HIDDEN_SIZE, HIDDEN_SIZE), jnp.float32),
        jnp.zeros(HIDDEN_SIZE),
        init(.01)(actor, (HIDDEN_SIZE, actions), jnp.float32),
        jnp.zeros(actions),
        init(1)(critic, (HIDDEN_SIZE, 1), jnp.float32),
        jnp.zeros(1),
        log_std,
    )


def network(params: PolicyParams, obs: jax.Array, *, xp=jnp):
    hidden = xp.tanh(obs @ params.input_weights + params.input_bias)
    hidden = xp.tanh(hidden @ params.hidden_weights + params.hidden_bias)
    mean = hidden @ params.actor_weights + params.actor_bias
    value = (hidden @ params.critic_weights + params.critic_bias)[..., 0]
    return mean, xp.clip(params.log_std, -4, -.25), value


def gaussian_log_prob(latent: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    normalized = (latent - mean) * jnp.exp(-log_std)
    return jnp.sum(-.5 * (normalized ** 2 + jnp.log(2 * jnp.pi)) - log_std, axis=-1)


def save_policy(path: Path, params: PolicyParams) -> None:
    weights = {name: np.asarray(value) for name, value in params._asdict().items()}
    if not all(np.isfinite(value).all() for value in weights.values()):
        raise ValueError("refusing to save non-finite policy weights")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with staged.open("wb") as output:
            np.savez(output, **weights)
        staged.replace(path)


def load_policy(path: Path) -> PolicyParams:
    with np.load(path) as payload:
        weights = [payload[name] for name in PolicyParams._fields]
    if not all(np.isfinite(value).all() for value in weights):
        raise ValueError(f"{path} contains non-finite policy weights")
    return PolicyParams(*(jnp.asarray(value) for value in weights))
