"""Batched PPO shared by the solo training tasks."""

from typing import Any, NamedTuple

import jax
from jax.example_libraries import optimizers
import jax.numpy as jnp

from train.policy import PolicyParams, gaussian_log_prob

CLIP = .2


class Transition(NamedTuple):
    obs: jax.Array
    latent: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    task_metrics: Any


class Batch(NamedTuple):
    obs: jax.Array
    latent: jax.Array
    log_prob: jax.Array
    advantage: jax.Array
    target: jax.Array


class TrainingState(NamedTuple):
    optimizer: optimizers.OptimizerState
    env: Any
    obs: jax.Array
    key: jax.Array
    gradient_step: jax.Array


def ppo_loss(
    actor_critic, params: PolicyParams, batch: Batch, *,
    reference: PolicyParams | None = None, imitation_weight: float = 0., categorical: bool = False,
) -> jax.Array:
    mean, log_std, value = actor_critic(params, batch.obs)

    if categorical:
        logs = jax.nn.log_softmax(mean, axis=-1)
        log_prob = jnp.take_along_axis(logs, batch.latent[..., None], axis=-1)[..., 0]
        entropy = -(jnp.exp(logs) * logs).sum(axis=-1).mean()
    else:
        # PPO ratios use latent actions. The tanh log-Jacobian cancels in the ratio.
        log_prob = gaussian_log_prob(batch.latent, mean, log_std)
        entropy = (log_std + .5 * jnp.log(2 * jnp.pi * jnp.e)).sum(axis=-1).mean()
    log_ratio = log_prob - batch.log_prob
    ratio = jnp.exp(jnp.clip(log_ratio, -10, 10))
    clipped = jnp.clip(ratio, 1 - CLIP, 1 + CLIP)
    policy_loss = -jnp.minimum(ratio * batch.advantage, clipped * batch.advantage).mean()

    value_error = jnp.abs(value - batch.target)
    quadratic = jnp.minimum(value_error, 1)
    value_loss = jnp.mean(.5 * quadratic ** 2 + value_error - quadratic)

    loss = policy_loss + .5 * value_loss - .001 * entropy

    if reference is not None and imitation_weight:
        ref_mean, ref_log_std, _ = actor_critic(reference, batch.obs)
        log_scale = ref_log_std - log_std
        mean_error = (ref_mean - mean) * jnp.exp(-log_std)
        # KL from the frozen imitation distribution to the current policy.
        kl = .5 * (jnp.expm1(2 * log_scale) - 2 * log_scale + mean_error ** 2)
        loss += imitation_weight * kl.mean()

    return loss


def estimate_advantage(trajectory, final_value, discount, gae_lambda, reward_scale):
    def backward(carry, transition):
        next_value, advantage = carry
        # A team reward and terminal flag apply to each agent's own value estimate.
        agent_axes = (1,) * (transition.value.ndim - transition.reward.ndim)
        done = transition.done.reshape(transition.done.shape + agent_axes)
        reward = transition.reward.reshape(transition.reward.shape + agent_axes)
        continuation = discount * (~done)
        delta = reward_scale * reward + continuation * next_value - transition.value
        advantage = delta + continuation * gae_lambda * advantage
        return (transition.value, advantage), advantage

    _, advantage = jax.lax.scan(
        backward, (final_value, jnp.zeros_like(final_value)), trajectory, reverse=True,
    )
    return advantage


def make_trainer(
    reset, step, init_policy, actor_critic, task_metrics, summarize,
    num_envs: int, rollout_steps: int, epochs: int, minibatches: int, *,
    discount: float, gae_lambda: float = .95, reward_scale: float = .1, learning_rate: float = 1e-4,
    reference: PolicyParams | None = None, imitation_weight: float = 0., categorical: bool = False,
):
    opt_init, opt_update, get_params = optimizers.adam(learning_rate)
    step_envs = jax.vmap(step)
    reset_envs = jax.vmap(reset)
    batch_size = num_envs * rollout_steps

    def initialize(key: jax.Array, params: PolicyParams | None = None) -> TrainingState:
        key, policy_key, env_key = jax.random.split(key, 3)
        state, obs = reset_envs(jax.random.split(env_key, num_envs))
        if params is None:
            params = init_policy(policy_key)
        return TrainingState(opt_init(params), state, obs, key, jnp.int32(0))

    def reset_finished(key, state, obs, done):
        keys = jax.random.split(key, num_envs)
        return jax.vmap(
            lambda key, state, obs, done: jax.lax.cond(done, lambda: reset(key), lambda: (state, obs)),
        )(keys, state, obs, done)

    @jax.jit
    def update(state: TrainingState):
        params = get_params(state.optimizer)

        def collect(carry, _):
            env_state, obs, key = carry
            key, action_key, reset_key = jax.random.split(key, 3)

            mean, log_std, value = actor_critic(params, obs)
            if categorical:
                latent = jax.random.categorical(action_key, mean, axis=-1)
                logs = jax.nn.log_softmax(mean, axis=-1)
                log_prob = jnp.take_along_axis(logs, latent[..., None], axis=-1)[..., 0]
                action = latent
            else:
                latent = mean + jnp.exp(log_std) * jax.random.normal(action_key, mean.shape)
                log_prob = gaussian_log_prob(latent, mean, log_std)
                action = jnp.tanh(latent)

            env_next, next_obs, reward, done = step_envs(env_state, action)
            transition = Transition(
                obs, latent, log_prob, value, reward, done,
                task_metrics(env_state, env_next, obs),
            )

            # Keep the completed episode's metrics before swapping in a fresh start.
            env_next, next_obs = jax.lax.cond(
                jnp.any(done), lambda: reset_finished(reset_key, env_next, next_obs, done),
                lambda: (env_next, next_obs),
            )
            return (env_next, next_obs, key), transition

        (env_state, obs, key), trajectory = jax.lax.scan(
            collect, (state.env, state.obs, state.key), None, length=rollout_steps,
        )

        _, _, final_value = actor_critic(params, obs)
        advantage = estimate_advantage(trajectory, final_value, discount, gae_lambda, reward_scale)
        target = advantage + trajectory.value
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        batch = Batch(trajectory.obs, trajectory.latent, trajectory.log_prob, advantage, target)
        batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)

        def loss(params, sample):
            return ppo_loss(actor_critic, params, sample, reference=reference, imitation_weight=imitation_weight,
                            categorical=categorical)

        def epoch(carry, _):
            optimizer, gradient_step, key = carry
            key, shuffle_key = jax.random.split(key)
            order = jax.random.permutation(shuffle_key, batch_size).reshape(minibatches, -1)

            def minibatch(carry, indices):
                optimizer, gradient_step = carry
                sample = jax.tree.map(lambda x: x[indices], batch)

                objective, gradient = jax.value_and_grad(loss)(get_params(optimizer), sample)
                gradient = optimizers.clip_grads(gradient, .5)
                return (opt_update(gradient_step, gradient, optimizer), gradient_step + 1), objective

            (optimizer, gradient_step), losses = jax.lax.scan(minibatch, (optimizer, gradient_step), order)
            return (optimizer, gradient_step, key), losses.mean()

        (optimizer, gradient_step, key), losses = jax.lax.scan(
            epoch, (state.optimizer, state.gradient_step, key), None, length=epochs,
        )

        finite_optimizer = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(optimizer)]))
        finite = finite_optimizer & jnp.all(jnp.isfinite(losses))
        metrics = summarize(trajectory.task_metrics, losses.mean(), finite)
        return TrainingState(optimizer, env_state, obs, key, gradient_step), metrics

    return initialize, update, get_params
