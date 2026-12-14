"""Learn dock preferences with PPO above the coordinated alliance driver."""

import argparse
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from env.coral_alliance import AGENTS, JAM_COST, OBSERVATION_SIZE as FIELD_OBS, CoralAllianceEnv, State, open_levels
from env.coral_env import CORAL_DISCOUNT, EMPTY, EPISODE_TICKS
from env.coral_scene import REEF_COLUMNS, REEF_LEVELS
from env.coral_team import DOCKS, Reservations, TeamRouting
from env.coral_traffic import DECISION_TICKS
from train.alliance_policy import actor_critic
from train.alliance_recording import play_match
from train.coral_team_baseline import TeamControl
from train.policy import init_network, load_policy
from train.ppo import make_trainer
from train.ppo_alliance import describe, summarize
from train.ppo_traffic import BestCheckpoint, check_traffic_shape, task_metrics
from train.run import add_training_options, run_training, validate_options

ACTIONS = 1 + DOCKS
OBSERVATION_SIZE = FIELD_OBS + AGENTS * 2 * DOCKS + ACTIONS
AUTO_BIAS = .35


class TeamState(NamedTuple):
    field: State
    reservations: Reservations
    contact_ticks: jax.Array
    jam_ticks: jax.Array


class TeamEnv:
    def __init__(self, field):
        self.field = field
        self.routing = TeamRouting(field)

    def observe(self, qpos, qvel, mechanism, tick, reservations, *, xp):
        field = self.field
        base = field.observation(qpos, qvel, mechanism, tick, xp=xp)
        pose = field.poses(qpos)
        levels = open_levels(mechanism.occupied, xp=xp)
        active = self.routing.release(reservations, pose, mechanism, levels, xp=xp)
        free = self.routing.available(active.targets, active.departing, levels, xp=xp)
        dock_ids = xp.arange(DOCKS)
        reefs = dock_ids < REEF_COLUMNS
        held = mechanism.cargo != EMPTY
        eligible = (held[:, None] == reefs) & free
        eligible &= ((active.targets < 0) & (active.departing < 0))[:, None]

        # Keep exploration near the best available docks and preserve L4 priority.
        l4 = xp.concatenate((levels == REEF_LEVELS - 1, ~reefs[REEF_COLUMNS:]))
        top = eligible & l4
        eligible = xp.where(top.any(axis=1, keepdims=True), top, eligible)
        distance = xp.linalg.norm(pose[:, None, :2] - xp.asarray(self.routing.docks)[None, :, :2], axis=-1)
        nearest = xp.min(xp.where(eligible, distance, xp.inf), axis=1, keepdims=True)
        eligible &= distance <= nearest + 2.4
        mask = xp.concatenate((xp.ones((AGENTS, 1), dtype=bool), eligible), axis=1)
        agent_order = (xp.arange(AGENTS)[:, None] + xp.arange(AGENTS)) % AGENTS
        reserved = active.targets[agent_order, None] == dock_ids
        departing = active.departing[agent_order, None] == dock_ids
        return xp.column_stack((base, reserved.reshape(AGENTS, -1), departing.reshape(AGENTS, -1), mask)).astype(xp.float32)

    def reset(self, key):
        field, _ = self.field.reset(key)
        reservations = self.routing.reset(xp=jnp)
        state = TeamState(field, reservations, jnp.int32(0), jnp.int32(0))
        obs = self.observe(field.physics.qpos, field.physics.qvel, field.mechanism, field.tick, reservations, xp=jnp)
        return state, obs

    def training_step(self, state, choice):
        requests = choice - 1

        def advance(i, carry):
            def step(carry):
                current, reward, _ = carry
                frame = current.field
                pose = self.field.poses(frame.physics.qpos)
                velocity = frame.physics.qvel[self.field.velocity_indices]
                reservations = self.routing.allocate(current.reservations, pose, frame.mechanism, requests, xp=jnp)
                action = self.routing.drive(reservations, pose, velocity, frame.mechanism, xp=jnp)
                frame, _, points, done = self.field.step(frame, action)
                gained = points - JAM_COST * frame.jammed
                updated = TeamState(frame, reservations, current.contact_ticks + frame.bumper_contact,
                                    current.jam_ticks + frame.jammed)
                return updated, reward + CORAL_DISCOUNT ** i * gained, done

            return jax.lax.cond(carry[2], lambda: carry, lambda: step(carry))

        initial = state._replace(contact_ticks=jnp.int32(0), jam_ticks=jnp.int32(0))
        updated, reward, done = jax.lax.fori_loop(0, DECISION_TICKS, advance,
                                                 (initial, jnp.float32(0), jnp.bool_(False)))
        frame = updated.field
        obs = self.observe(frame.physics.qpos, frame.physics.qvel, frame.mechanism, frame.tick,
                           updated.reservations, xp=jnp)
        return updated, jnp.where(frame.healthy, obs, 0), reward, done


def init_policy(key):
    agents = [init_network(k, OBSERVATION_SIZE, jnp.zeros(ACTIONS)) for k in jax.random.split(key, AGENTS)]
    params = jax.tree.map(lambda *values: jnp.stack(values), *agents)
    return params._replace(actor_bias=params.actor_bias.at[:, 0].set(AUTO_BIAS))


def policy(params, obs, *, xp=jnp):
    logits, scale, value = actor_critic(params, obs, xp=xp)
    return xp.where(obs[..., -ACTIONS:] > .5, logits, -1e9), scale, value


def team_control(env, params):
    weights = jax.device_get(params)
    controller = TeamControl(env.field)

    def control(data, mechanism, tick, jam_age):
        if tick % DECISION_TICKS == 0:
            obs = env.observe(data.qpos, data.qvel, mechanism, tick, controller.reservations, xp=np)
            logits, _, _ = policy(weights, obs, xp=np)
            controller.requests = logits.argmax(axis=1) - 1
        return controller(data, mechanism, tick, jam_age)

    return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(parser, episode_ticks=EPISODE_TICKS,
                         checkpoint=Path("checkpoints/coral_team_ppo_latest.npz"), num_envs=4)
    parser.set_defaults(rollout_steps=32, epochs=2)
    parser.add_argument("--best-checkpoint", type=Path, help="Defaults to the checkpoint stem with a _best suffix.")
    parser.add_argument("--final-replay", type=Path, help="Record a full match from the best evaluated checkpoint.")
    args = parser.parse_args()
    weights = validate_options(parser, args)
    best_path = args.best_checkpoint or args.checkpoint.with_stem(args.checkpoint.stem.removesuffix("_latest") + "_best")
    outputs = [args.checkpoint, best_path] + ([args.final_replay] if args.final_replay else [])
    if any(path.suffix != ".npz" for path in outputs) or len(set(path.resolve() for path in outputs)) != len(outputs):
        parser.error("latest, best and replay must have distinct .npz paths")

    initial = init_policy(jax.random.fold_in(jax.random.key(args.seed), 5))
    try:
        if weights is not None:
            check_traffic_shape(weights, initial, name="team PPO")
        previous_best = load_policy(best_path) if best_path.is_file() else None
        if previous_best is not None:
            check_traffic_shape(previous_best, initial, name="team PPO")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    field = CoralAllianceEnv()
    evaluation = TeamEnv(field)
    training = evaluation if args.episode_ticks == EPISODE_TICKS else TeamEnv(CoralAllianceEnv(episode_ticks=args.episode_ticks))
    best = BestCheckpoint(evaluation, best_path, evaluate_drills=False)
    if previous_best is not None:
        best.consider(previous_best, "previous best", lambda: team_control(evaluation, previous_best))
    best.consider(initial, "coordinated baseline", lambda: TeamControl(field))
    if weights is not None:
        best.consider(weights, "warm start", lambda: team_control(evaluation, weights))

    initialize, update, get_params = make_trainer(
        training.reset, training.training_step, init_policy, policy, task_metrics, summarize,
        args.num_envs, args.rollout_steps, args.epochs, args.minibatches,
        discount=CORAL_DISCOUNT ** DECISION_TICKS, gae_lambda=.97, learning_rate=5e-4, categorical=True,
    )

    def capture(params, key, path):
        best.consider(params, "training checkpoint", lambda: team_control(evaluation, params))
        return play_match(field, team_control(evaluation, params), key, path).describe()

    params = run_training(args, initialize, update, get_params, initial if weights is None else weights,
                          describe, capture, "coral-team-ppo-")
    best.consider(params, "latest", lambda: team_control(evaluation, params))
    if args.final_replay is not None and best.params is not None:
        result = play_match(field, team_control(evaluation, best.params), best.keys[0], args.final_replay)
        print(f"Recorded {args.final_replay} | {result.describe()}", flush=True)


if __name__ == "__main__":
    main()
