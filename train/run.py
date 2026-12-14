"""Checkpointing and elapsed-time recording for PPO runs."""

import argparse
import math
from pathlib import Path
from tempfile import mkdtemp
import time

import jax

from train.policy import load_policy, save_policy


def add_training_options(parser: argparse.ArgumentParser, *, episode_ticks: int, checkpoint: Path,
                         num_envs: int = 32):
    parser.add_argument("--num-envs", type=int, default=num_envs)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--episode-ticks", type=int, default=episode_ticks)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--updates", type=int, help="Number of PPO updates. Defaults to 100 without a time budget.")
    budget.add_argument("--train-minutes", type=float, help="Stop after this many minutes spent on PPO updates.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--warm-start", type=Path, help="Start from finite saved weights with a fresh optimizer.")
    parser.add_argument("--record-every-minutes", type=float, default=6.0,
                        help="Training minutes between replay captures. Set 0 to disable.")
    parser.add_argument("--recordings-dir", type=Path, default=Path("recordings"),
                        help="Parent directory for a new per-run folder of replays.")


def validate_options(parser, args):
    counts = (args.num_envs, args.rollout_steps, args.episode_ticks, args.epochs, args.minibatches)
    if min(counts) < 1 or args.num_envs * args.rollout_steps % args.minibatches:
        parser.error("counts must be positive and the rollout batch must divide evenly into minibatches")
    if args.updates is not None and args.updates < 1:
        parser.error("--updates must be positive")
    if args.train_minutes is not None and (not math.isfinite(args.train_minutes) or args.train_minutes <= 0):
        parser.error("--train-minutes must be finite and positive")
    if not math.isfinite(args.record_every_minutes) or args.record_every_minutes < 0:
        parser.error("--record-every-minutes must be finite and nonnegative")
    if args.checkpoint.suffix != ".npz":
        parser.error("--checkpoint must have an .npz extension")
    if args.warm_start is not None:
        try:
            return load_policy(args.warm_start)
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
    return None


def run_training(args, initialize, update, get_params, weights, describe, capture, prefix: str):
    time_budget = args.train_minutes * 60 if args.train_minutes is not None else math.inf
    update_budget = args.updates or (100 if args.train_minutes is None else math.inf)
    recording_interval = args.record_every_minutes * 60 or math.inf
    key = jax.random.key(args.seed)
    state = initialize(key, weights)
    recording_key = jax.random.fold_in(key, 1)
    recordings_dir = None
    recording_index = 1
    elapsed = 0.0
    index = 0

    print(f"Compiling training on {jax.devices()[0]} with {args.num_envs} environments", flush=True)
    jax.block_until_ready(state)
    compiled_update = update.lower(state).compile()
    try:
        while index < update_budget and elapsed < time_budget:
            started = time.monotonic()
            candidate, metrics = jax.block_until_ready(compiled_update(state))
            elapsed += time.monotonic() - started
            index += 1
            if not bool(metrics.finite):
                save_policy(args.checkpoint, get_params(state.optimizer))
                raise SystemExit(f"Update {index} produced a non-finite PPO update. "
                                 f"Saved the previous finite policy to {args.checkpoint}.")
            state = candidate
            if index == 1 or index % 10 == 0 or index == update_budget or elapsed >= time_budget or metrics.physics_resets:
                print(f"Update {index} | training {elapsed / 60:.2f} min | {describe(metrics)}", flush=True)
            if index % 10 == 0:
                save_policy(args.checkpoint, get_params(state.optimizer))

            while recording_index * recording_interval <= min(elapsed, time_budget):
                if recordings_dir is None:
                    args.recordings_dir.mkdir(parents=True, exist_ok=True)
                    recordings_dir = Path(mkdtemp(prefix=prefix, dir=args.recordings_dir))
                params = get_params(state.optimizer)
                save_policy(args.checkpoint, params)
                scheduled = recording_index * recording_interval
                minutes, seconds = divmod(round(scheduled), 60)
                path = recordings_dir / f"episode_{recording_index:02d}_{minutes:02d}m{seconds:02d}s.npz"
                print(f"Recording {path.name} at {scheduled / 60:g} training min", flush=True)
                try:
                    summary = capture(params, recording_key, path)
                except FloatingPointError as error:
                    print(f"Recording failed: {error}. Continuing training.", flush=True)
                else:
                    print(f"Recorded {path} | {summary}", flush=True)
                recording_index += 1
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving the latest policy.", flush=True)

    params = get_params(state.optimizer)
    save_policy(args.checkpoint, params)
    print(f"Saved policy to {args.checkpoint}")
    return params
