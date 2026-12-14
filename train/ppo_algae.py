"""Train the single-robot algae-contact policy with batched MJX and PPO."""

import argparse
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from env.algae_env import AlgaeEnv, EPISODE_TICKS, TARGET_DISTANCE_SCALE
from train.algae_policy import (
    PolicyParams,
    actor_critic,
    init_policy,
)
from train.algae_recording import make_recorder, save_recording
from train import ppo
from train.ppo import Batch
from train.run import add_training_options, run_training, validate_options


class UpdateMetrics(NamedTuple):
    contact_rate: jax.Array
    nearest_distance: jax.Array
    physics_resets: jax.Array
    loss: jax.Array
    finite: jax.Array


def ppo_loss(params: PolicyParams, batch: Batch) -> jax.Array:
    return ppo.ppo_loss(actor_critic, params, batch)


def make_trainer(env: AlgaeEnv, num_envs: int, rollout_steps: int, epochs: int, minibatches: int):
    def metrics(_, next_state, obs):
        return next_state.touching, ~next_state.healthy, jnp.linalg.norm(obs[..., :2], axis=-1)

    def summarize(stats, loss, finite):
        contact, failed, distance = stats
        return UpdateMetrics(contact.mean(), distance.mean() * TARGET_DISTANCE_SCALE, failed.sum(), loss, finite)

    return ppo.make_trainer(
        env.reset, env.step, init_policy, actor_critic, metrics, summarize,
        num_envs, rollout_steps, epochs, minibatches, discount=.995,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(parser, episode_ticks=EPISODE_TICKS, checkpoint=Path("checkpoints/algae_policy.npz"))
    args = parser.parse_args()
    weights = validate_options(parser, args)
    env = AlgaeEnv(episode_ticks=args.episode_ticks)
    initialize, update, get_params = make_trainer(
        env, args.num_envs, args.rollout_steps, args.epochs, args.minibatches,
    )
    record = make_recorder(env)

    def describe(metrics):
        return (f"contact ticks {float(metrics.contact_rate):.1%} | "
                f"nearest algae {float(metrics.nearest_distance):.2f} m | "
                f"physics resets {int(metrics.physics_resets)} | loss {float(metrics.loss):.4f}")

    def capture(params, key, path):
        positions, contacts = record(params, key)
        return f"contact ticks {save_recording(path, positions, contacts)}/{env.episode_ticks}"

    run_training(args, initialize, update, get_params, weights, describe, capture, "algae-")


if __name__ == "__main__":
    main()
