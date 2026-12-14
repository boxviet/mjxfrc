"""Train three independent PPO policies in the same REEFSCAPE alliance."""

import argparse
import math
from pathlib import Path
from typing import NamedTuple

import jax

from env.coral_alliance import CORAL_DISCOUNT, EPISODE_TICKS, REEF_COLUMNS, STAGES, CoralAllianceEnv
from env.coral_env import POLICY_TIMESTEP
from train.alliance_policy import actor_critic, init_policy, warm_start
from train.alliance_recording import capture_episode
from train.policy import load_policy
from train.ppo import make_trainer
from train.run import add_training_options, run_training, validate_options


class Metrics(NamedTuple):
    pickups: jax.Array
    scores: jax.Array
    cycles: jax.Array
    points: jax.Array
    levels: jax.Array
    bumper_ticks: jax.Array
    physics_resets: jax.Array
    jam_ticks: jax.Array
    loss: jax.Array
    finite: jax.Array


def task_metrics(previous, current, _):
    before, after = previous.mechanism, current.mechanism
    return (
        after.pickups - before.pickups, after.scores - before.scores, after.cycles - before.cycles,
        after.points - before.points, (after.occupied & ~before.occupied).sum(axis=-1),
        current.bumper_contact, ~current.healthy, current.jammed,
    )


def summarize(values, loss, finite):
    return Metrics(*(value.sum(axis=(0, 1)) for value in values), loss, finite)


def describe(metrics):
    return (f"team points {int(metrics.points.sum())} | scores per robot {metrics.scores.tolist()} | "
            f"pickups {metrics.pickups.tolist()} | cycles {metrics.cycles.tolist()} | "
            f"L1-L4 scores {metrics.levels.tolist()} | bumper contact ticks {int(metrics.bumper_ticks)} | "
            f"wedged seconds {int(metrics.jam_ticks) * POLICY_TIMESTEP:.2f} | "
            f"physics resets {int(metrics.physics_resets)} | loss {float(metrics.loss):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(
        parser, episode_ticks=EPISODE_TICKS, checkpoint=Path("checkpoints/coral_alliance.npz"), num_envs=4,
    )
    parser.add_argument("--stage", choices=STAGES, default="cycle",
                        help="Cycle starts empty at the stations. Finish starts all three robots loaded at the reef.")
    parser.add_argument("--prefill-l4", type=int, default=0,
                        help="Randomly fill up to this many L4 slots at the beginning of a cycle episode.")
    parser.add_argument("--imitation-weight", type=float, default=0.,
                        help="Optional PPO penalty on drift from the warm-start or specified reference.")
    parser.add_argument("--imitation-reference", type=Path)
    parser.add_argument("--final-replay", type=Path)
    args = parser.parse_args()
    weights = validate_options(parser, args)
    if not 0 <= args.prefill_l4 <= REEF_COLUMNS or (args.prefill_l4 and args.stage != "cycle"):
        parser.error("L4 prefill must be between 0 and 12 and requires the cycle stage")
    if args.final_replay is not None and args.final_replay.suffix != ".npz":
        parser.error("--final-replay must have an .npz extension")
    if not math.isfinite(args.imitation_weight) or args.imitation_weight < 0:
        parser.error("--imitation-weight must be finite and nonnegative")
    if args.imitation_reference is not None and not args.imitation_weight:
        parser.error("--imitation-reference requires a positive --imitation-weight")
    if args.imitation_weight and weights is None:
        parser.error("--imitation-weight requires --warm-start")

    reference = None
    if weights is not None:
        expected = init_policy(jax.random.key(0))
        try:
            weights = warm_start(weights, expected)
            if args.imitation_weight:
                reference = weights if args.imitation_reference is None else warm_start(
                    load_policy(args.imitation_reference), expected,
                )
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))

    env = CoralAllianceEnv(args.stage, args.episode_ticks, prefill_l4=args.prefill_l4)
    initialize, update, get_params = make_trainer(
        env.reset, env.training_step, init_policy, actor_critic, task_metrics, summarize,
        args.num_envs, args.rollout_steps, args.epochs, args.minibatches,
        discount=CORAL_DISCOUNT, gae_lambda=.97, learning_rate=1e-4 if weights is not None else 3e-4,
        reference=reference, imitation_weight=args.imitation_weight,
    )

    def capture(params, key, path):
        return capture_episode(env, params, key, path)

    print(f"Training three alliance policies | stage {args.stage}", flush=True)
    params = run_training(args, initialize, update, get_params, weights, describe, capture, "coral-alliance-")
    if args.final_replay is not None:
        evaluation = CoralAllianceEnv(args.stage, args.episode_ticks) if args.prefill_l4 else env
        summary = capture_episode(evaluation, params, jax.random.fold_in(jax.random.key(args.seed), 1), args.final_replay)
        print(f"Recorded {args.final_replay} | {summary}", flush=True)


if __name__ == "__main__":
    main()
