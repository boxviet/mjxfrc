"""Train a station-to-reef policy, from a preloaded finish to an empty start."""

import argparse
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from env.coral_env import CORAL_DISCOUNT, EPISODE_TICKS, OBSERVATION_SIZE, STAGES, CoralEnv
from train.coral_recording import capture_episode
from train.policy import init_network, load_policy, network
from train.ppo import make_trainer
from train.run import add_training_options, run_training, validate_options


class Metrics(NamedTuple):
    pickups: jax.Array
    scores: jax.Array
    cycles: jax.Array
    points: jax.Array
    physics_resets: jax.Array
    loss: jax.Array
    finite: jax.Array


def init_policy(key: jax.Array):
    return init_network(key, OBSERVATION_SIZE, jnp.array([-2.3, -2.3, -2.3, -.65, -.65]))


def task_metrics(previous, current, _):
    before, after = previous.mechanism, current.mechanism
    return (
        after.pickups - before.pickups,
        after.scores - before.scores,
        after.cycles - before.cycles,
        after.points - before.points,
        ~current.healthy,
    )


def summarize(values, loss, finite):
    return Metrics(*(value.sum() for value in values), loss, finite)


def describe(metrics):
    return (f"station pickups {int(metrics.pickups)} | scores {int(metrics.scores)} | "
            f"cycles {int(metrics.cycles)} | points {int(metrics.points)} | "
            f"physics resets {int(metrics.physics_resets)} | loss {float(metrics.loss):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(
        parser, episode_ticks=EPISODE_TICKS, checkpoint=Path("checkpoints/coral_policy.npz"), num_envs=8,
    )
    parser.add_argument("--stage", choices=STAGES, default="finish",
                        help="finish: loaded and aligned; deliver: loaded with an offset; cycle: empty at a station.")
    parser.add_argument("--final-replay", type=Path, help="Save a deterministic episode with the final weights.")
    parser.add_argument("--prefill-l4", type=int, default=0,
                        help="Randomly fill up to this many L4 slots in cycle training.")
    parser.add_argument("--imitation-weight", type=float, default=0.,
                        help="Weight on the KL penalty to the frozen imitation policy.")
    parser.add_argument("--imitation-reference", type=Path,
                        help="Frozen imitation checkpoint. Defaults to --warm-start when the penalty is enabled.")
    args = parser.parse_args()

    weights = validate_options(parser, args)
    if weights is not None:
        expected = init_policy(jax.random.key(0))
        if any(value.shape != reference.shape for value, reference in zip(weights, expected)):
            parser.error("--warm-start requires a coral policy checkpoint")

    if not math.isfinite(args.imitation_weight) or args.imitation_weight < 0:
        parser.error("--imitation-weight must be finite and nonnegative")
    if args.imitation_reference is not None and not args.imitation_weight:
        parser.error("--imitation-reference requires a positive --imitation-weight")

    reference = None
    if args.imitation_weight:
        if weights is None:
            parser.error("--imitation-weight requires --warm-start")

        # Usually we start from the same weights we're trying to stay close to.
        reference = weights
        if args.imitation_reference is not None:
            try:
                reference = load_policy(args.imitation_reference)
            except (OSError, KeyError, ValueError) as error:
                parser.error(str(error))

        if any(value.shape != initial.shape for value, initial in zip(reference, weights)):
            parser.error("--imitation-reference requires a coral policy checkpoint")

    if args.final_replay is not None and args.final_replay.suffix != ".npz":
        parser.error("--final-replay must have an .npz extension")
    if not 0 <= args.prefill_l4 <= 12 or (args.prefill_l4 and args.stage != "cycle"):
        parser.error("--prefill-l4 must be between 0 and 12 and requires the cycle stage")

    env = CoralEnv(args.stage, args.episode_ticks, prefill_l4=args.prefill_l4)
    initialize, update, get_params = make_trainer(
        env.reset, env.training_step, init_policy, network, task_metrics, summarize,
        args.num_envs, args.rollout_steps, args.epochs, args.minibatches,
        discount=CORAL_DISCOUNT, gae_lambda=.97, learning_rate=1e-4 if weights is not None else 3e-4,
        reference=reference, imitation_weight=args.imitation_weight,
    )

    def capture(params, key, path):
        return capture_episode(env, params, key, path)

    print(f"Coral curriculum stage: {args.stage}", flush=True)
    params = run_training(args, initialize, update, get_params, weights, describe, capture, f"coral-{args.stage}-")

    if args.final_replay is not None:
        evaluation = CoralEnv(args.stage, args.episode_ticks) if args.prefill_l4 else env
        summary = capture_episode(evaluation, params, jax.random.fold_in(jax.random.key(args.seed), 1), args.final_replay)
        print(f"Recorded {args.final_replay} | {summary}", flush=True)


if __name__ == "__main__":
    main()
