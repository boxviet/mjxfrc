"""Initialize the coral policy from successful station-to-reef demonstrations."""

import argparse
from pathlib import Path

import jax
from jax.example_libraries import optimizers
import jax.numpy as jnp
import numpy as np

from env.coral_env import CAN_INTAKE, CAN_SCORE, DRIVE_SCALE, EPISODE_TICKS, IDLE, TARGET_DISTANCE_SCALE, CoralEnv
from train.coral_recording import NativeCoralEpisode, capture_episode
from train.policy import network, save_policy
from train.ppo_coral import init_policy


def reference_action(obs: np.ndarray) -> np.ndarray:
    """Drive to the observed dock pose, then request the indicated transfer."""
    offset = obs[:2] * TARGET_DISTANCE_SCALE
    distance = np.linalg.norm(offset)
    translation = offset * min(2., 1.2 / max(float(distance), 1e-6))
    yaw_rate = np.clip(2.0 * np.arctan2(obs[2], obs[3]), -1.5, 1.5)
    return np.array([
        translation[0] / DRIVE_SCALE[0], translation[1] / DRIVE_SCALE[1], yaw_rate / DRIVE_SCALE[2],
        obs[CAN_INTAKE], obs[CAN_SCORE],
    ], dtype=np.float32)


def examples(env: CoralEnv, seed: jax.Array, count: int, cycles: int) -> tuple[np.ndarray, np.ndarray]:
    observations, actions = [], []
    for index in range(2 * count):
        episode = NativeCoralEpisode(env, jax.random.fold_in(seed, index))
        episode_obs, episode_actions = [], []
        while not episode.done and episode.mechanism.cycles < cycles:
            obs = episode.observe()
            action = reference_action(obs)
            if episode.mechanism.operation == IDLE:
                episode_obs.append(obs)
                episode_actions.append(action)
            episode.step(action)
        if episode.mechanism.cycles >= cycles:
            observations.append(np.asarray(episode_obs))
            actions.append(np.asarray(episode_actions))
            if len(observations) == count:
                return np.concatenate(observations), np.concatenate(actions)
    raise RuntimeError(f"only {len(observations)} of {count} required demonstrations succeeded")


def imitate(obs: np.ndarray, actions: np.ndarray, key: jax.Array, steps: int):
    key, init_key = jax.random.split(key)
    init, update, params = optimizers.adam(.001)
    state = init(init_policy(init_key))
    obs, targets = jnp.asarray(obs), jnp.asarray(actions)
    events = jnp.asarray(np.flatnonzero(np.any(actions[:, 3:] > 0, axis=1)))

    def loss(weights, indices, event_indices, time_key):
        # Equivalent maneuvers should work early and late in an episode.
        clock = jax.random.uniform(time_key, (len(indices) + len(event_indices),))
        motion_obs = obs[indices].at[:, -1].set(clock[:len(indices)])
        event_obs = obs[event_indices].at[:, -1].set(clock[len(indices):])
        mean, _, _ = network(weights, motion_obs)
        motion_loss = jnp.mean((jnp.tanh(mean[:, :3]) - targets[indices, :3]) ** 2)
        event_mean, _, _ = network(weights, event_obs)
        logits = jnp.concatenate((mean[:, 3:], event_mean[:, 3:]))
        labels = jnp.concatenate((targets[indices, 3:], targets[event_indices, 3:]))
        mechanism_loss = jnp.mean(jax.nn.softplus(logits) - labels * logits)
        return 4 * motion_loss + .25 * mechanism_loss

    @jax.jit
    def train_step(index, optimizer, key):
        motion_key, event_key, time_key = jax.random.split(key, 3)
        indices = jax.random.randint(motion_key, (128,), 0, len(obs))
        event_indices = jax.random.choice(event_key, events, (32,), replace=True)
        objective, gradient = jax.value_and_grad(loss)(params(optimizer), indices, event_indices, time_key)
        return update(index, gradient, optimizer), objective

    for index in range(steps):
        key, batch_key = jax.random.split(key)
        state, objective = train_step(index, state, batch_key)
    print(f"Final imitation loss {float(objective):.5f}", flush=True)
    return params(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--cycles", type=int, default=4, help="Complete cycles per demonstration.")
    parser.add_argument("--prefill-l4", type=int, default=8,
                        help="Maximum number of random L4 slots to occupy at the start of a demonstration.")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/coral_bootstrap.npz"))
    parser.add_argument("--final-replay", type=Path)
    args = parser.parse_args()
    if min(args.episodes, args.steps, args.cycles) < 1:
        parser.error("--episodes, --cycles, and --steps must be positive")
    if not 0 <= args.prefill_l4 <= 12:
        parser.error("--prefill-l4 must be between 0 and 12")
    if args.checkpoint.suffix != ".npz" or (args.final_replay and args.final_replay.suffix != ".npz"):
        parser.error("checkpoint and replay filenames must end in .npz")

    demo_key, train_key, eval_key = jax.random.split(jax.random.key(args.seed), 3)
    env = CoralEnv(stage="cycle", prefill_l4=args.prefill_l4)
    obs, actions = examples(env, demo_key, args.episodes, args.cycles)
    print(f"Collected {args.episodes} demonstrations with {args.cycles} cycles each "
          f"({len(obs)} action examples)", flush=True)
    trained = imitate(obs, actions, train_key, args.steps)
    save_policy(args.checkpoint, trained)
    print(f"Saved policy to {args.checkpoint}", flush=True)
    if args.final_replay is not None:
        summary = capture_episode(CoralEnv(stage="cycle", episode_ticks=EPISODE_TICKS), trained, eval_key, args.final_replay)
        print(f"Recorded {args.final_replay} | {summary}", flush=True)


if __name__ == "__main__":
    main()
