"""Compare coral checkpoints on fixed, matched two-minute starts."""

import argparse
from pathlib import Path

import jax
import numpy as np

from env.coral_env import CoralEnv, OBSERVATION_SIZE, ACTION_SIZE
from train.coral_recording import NativeCoralEpisode
from train.policy import load_policy, network

SEEDS = (601, 602, 603, 604)


def evaluate(weights, scenarios):
    cycles = points = 0

    for env in scenarios:
        for seed in SEEDS:
            episode = NativeCoralEpisode(env, jax.random.key(seed))

            while not episode.done:
                mean, _, _ = network(weights, episode.observe(), xp=np)
                episode.step(np.tanh(mean))

            cycles += int(episode.mechanism.cycles)
            points += int(episode.mechanism.points)

    return cycles, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()

    # Give every checkpoint the same starts on both reef layouts.
    scenarios = (CoralEnv(), CoralEnv(prefill_l4=8))

    for path in args.checkpoints:
        try:
            weights = jax.device_get(load_policy(path))
            if weights.input_weights.shape[0] != OBSERVATION_SIZE or weights.actor_bias.shape != (ACTION_SIZE,):
                raise ValueError("expected a coral policy checkpoint")

            cycles, points = evaluate(weights, scenarios)
        except (OSError, KeyError, ValueError, FloatingPointError) as error:
            parser.error(f"{path}: {error}")

        print(f"{path} | 8 episodes | {cycles} cycles | {points} points", flush=True)


if __name__ == "__main__":
    main()
