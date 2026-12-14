"""Measure a coordinated alliance baseline in the match simulator."""

import argparse
from pathlib import Path

import jax
import numpy as np

from env.coral_alliance import AGENTS, CoralAllianceEnv
from env.coral_env import POLICY_TIMESTEP
from env.coral_team import TeamRouting
from train.alliance_recording import play_match


class TeamControl:
    def __init__(self, env):
        self.routing = TeamRouting(env)
        self.reservations = self.routing.reset(xp=np)
        self.requests = np.full(AGENTS, -1, dtype=np.int32)

    def __call__(self, data, mechanism, tick, jam_age):
        env = self.routing.env
        pose = env.poses(data.qpos)
        velocity = data.qvel[env.velocity_indices]
        self.reservations = self.routing.allocate(self.reservations, pose, mechanism, self.requests, xp=np)
        return self.routing.drive(self.reservations, pose, velocity, mechanism, xp=np)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=8)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if not 1 <= args.starts <= 8:
        parser.error("--starts must be between 1 and 8")
    if args.replay and args.replay.suffix != ".npz":
        parser.error("--replay must be an .npz file")

    env = CoralAllianceEnv()
    keys = jax.random.split(jax.random.key(712), 8)[:args.starts]
    results = []
    for index, key in enumerate(keys):
        result = play_match(env, TeamControl(env), key, args.replay if index == 0 else None)
        results.append(result)
        print(f"Start {index + 1} | {result.describe()}", flush=True)
    print(f"Median points {np.median([result.points for result in results]):g} | "
          f"median wedged seconds {POLICY_TIMESTEP * np.median([result.jam_ticks for result in results]):.2f}")


if __name__ == "__main__":
    main()
