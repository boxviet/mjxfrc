"""Train alliance traffic choices with PPO and a frozen swerve policy."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from env.coral_alliance import AGENTS, CoralAllianceEnv
from env.coral_env import CORAL_DISCOUNT, EPISODE_TICKS, POLICY_TIMESTEP
from env.coral_traffic import AUTO, CHOICES, DECISION_TICKS, DRILL_TICKS, OBSERVATION_SIZE, CoralTrafficEnv, drill_complete
from train.alliance_policy import actor_critic, init_policy, warm_start
from train.alliance_recording import driving_control, play_match
from train.policy import init_network, load_policy, save_policy
from train.ppo import make_trainer
from train.ppo_alliance import describe, summarize
from train.run import add_training_options, run_training, validate_options


def init_traffic_policy(key):
    policies = [init_network(k, OBSERVATION_SIZE, jnp.zeros(CHOICES)) for k in jax.random.split(key, AGENTS)]
    params = jax.tree.map(lambda *values: jnp.stack(values), *policies)
    # Start greedy evaluation with the same decisions as the frozen driver.
    return params._replace(actor_bias=params.actor_bias.at[:, AUTO].set(2.8))


def traffic_policy(params, obs, *, xp=jnp):
    logits, scale, value = actor_critic(params, obs, xp=xp)
    return xp.where(obs[..., -CHOICES:] > .5, logits, -1e9), scale, value


def traffic_control(env, params):
    weights = jax.device_get(params)
    plan = None

    def control(data, mechanism, tick, jam_age):
        nonlocal plan
        if plan is None:
            plan = env.plan(np.full(AGENTS, AUTO), data.qpos, mechanism, xp=np)
        if tick % DECISION_TICKS == 0:
            obs = env.observe(data.qpos, data.qvel, mechanism, tick, plan, jam_age, xp=np)
            logits, _, _ = traffic_policy(weights, obs, xp=np)
            plan = env.plan(logits.argmax(axis=-1), data.qpos, mechanism, plan, xp=np)
        return env.drive(data.qpos, data.qvel, mechanism, tick, plan, xp=np)

    return control


def task_metrics(previous, current, _):
    before, after = previous.field.mechanism, current.field.mechanism
    return (
        after.pickups - before.pickups, after.scores - before.scores, after.cycles - before.cycles,
        after.points - before.points, (after.occupied & ~before.occupied).sum(axis=-1),
        current.contact_ticks, ~current.field.healthy, current.jam_ticks,
    )


class BestCheckpoint:
    def __init__(self, env, path, *, evaluate_drills=True):
        self.env = env
        self.path = path
        self.evaluate_drills = evaluate_drills
        self.keys = jax.random.split(jax.random.key(712), 8)
        self.rank = None
        self.params = None
        self.last_evaluated = None

    def drills(self, control_factory):
        reef_success = station_success = 0
        for variant, key in enumerate(self.keys[:6]):
            initial, _ = self.env.reset(key, drill_variant=variant)
            loaded = np.asarray(initial.started_loaded)
            result = play_match(self.env.field, control_factory(), key, initial=initial.field, max_ticks=DRILL_TICKS,
                                stop_when=lambda mechanism: drill_complete(loaded, mechanism, xp=np))
            clean_score = result.jam_ticks == 0 and (result.scores[loaded] > 0).all()
            if variant < 4:
                reef_success += int(clean_score)
            else:
                station_success += int(clean_score and (result.pickups[~loaded] > 0).all())
        return reef_success, station_success

    def consider(self, params, label, control_factory):
        if self.last_evaluated is not None and all(np.array_equal(a, b) for a, b in zip(params, self.last_evaluated)):
            return
        print(f"Evaluating {label} on eight fixed empty-reef starts", flush=True)
        try:
            results = []
            for key in self.keys:
                results.append(play_match(self.env.field, control_factory(), key))
                if len(results) == 4:
                    print(f"Evaluated four of eight starts for {label}", flush=True)
            if self.evaluate_drills:
                reef, station = self.drills(control_factory)
        except FloatingPointError as error:
            print(f"Evaluation failed for {label}: {error}", flush=True)
            return
        self.last_evaluated = params
        median_points = float(np.median([match.points for match in results]))
        median_jams = float(np.median([match.jam_ticks for match in results]))
        median_l4 = float(np.median([match.levels[-1] for match in results]))
        rank = (median_points, -median_jams, median_l4)
        print(f"{label} | median points {median_points:g} | median L4 {median_l4:g} | "
              f"median wedged seconds {median_jams * POLICY_TIMESTEP:.2f} | "
              f"points {[match.points for match in results]}", flush=True)
        if self.evaluate_drills:
            print(f"Clean 15-second drills | both loaded robots scored {reef}/4 | "
                  f"station clear and reload {station}/2", flush=True)
        if self.rank is None or rank > self.rank:
            save_policy(self.path, params)
            self.rank, self.params = rank, params
            print(f"Saved best policy to {self.path}", flush=True)


def check_traffic_shape(params, expected, *, name="traffic"):
    if any(value.shape != template.shape for value, template in zip(params, expected)):
        raise ValueError(f"expected a {name} checkpoint for --warm-start or --best-checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_options(parser, episode_ticks=EPISODE_TICKS,
                         checkpoint=Path("checkpoints/coral_traffic_latest.npz"), num_envs=4)
    parser.set_defaults(rollout_steps=32, epochs=2)
    parser.add_argument("--driver", type=Path, default=Path("checkpoints/coral_alliance_pilot.npz"),
                        help="Frozen solo or alliance driving checkpoint. Use the same driver when resuming.")
    parser.add_argument("--drill-probability", type=float, default=.35,
                        help="Fraction of starts in 15-second traffic drills. Use 1 for drills only.")
    parser.add_argument("--best-checkpoint", type=Path,
                        help="Defaults to the checkpoint stem with a _best suffix.")
    parser.add_argument("--final-replay", type=Path, help="Record the best policy on the fixed evaluation start.")
    args = parser.parse_args()
    weights = validate_options(parser, args)
    if not 0 <= args.drill_probability <= 1:
        parser.error("--drill-probability must be between 0 and 1")
    best_path = args.best_checkpoint or args.checkpoint.with_stem(args.checkpoint.stem.removesuffix("_latest") + "_best")
    paths = [args.driver, args.checkpoint, best_path] + ([args.final_replay] if args.final_replay else [])
    if any(path.suffix != ".npz" for path in paths) or len(set(path.resolve() for path in paths)) != len(paths):
        parser.error("driver, latest, best and replay paths must be distinct .npz files")
    initial = init_traffic_policy(jax.random.fold_in(jax.random.key(args.seed), 5))
    try:
        driver = warm_start(load_policy(args.driver), init_policy(jax.random.key(0)))
        if weights is not None:
            check_traffic_shape(weights, initial)
        previous_best = load_policy(best_path) if best_path.is_file() else None
        if previous_best is not None:
            check_traffic_shape(previous_best, initial)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    def drive(obs, *, xp):
        mean, _, _ = actor_critic(driver if xp is jnp else native_driver, obs, xp=xp)
        return xp.tanh(mean)

    native_driver = jax.device_get(driver)
    match_field = CoralAllianceEnv()
    field = match_field if args.episode_ticks == EPISODE_TICKS else CoralAllianceEnv(episode_ticks=args.episode_ticks)
    training = CoralTrafficEnv(field, drive, drill_probability=args.drill_probability)
    evaluation = CoralTrafficEnv(match_field, drive)
    best = BestCheckpoint(evaluation, best_path)
    print(f"Training traffic choices with frozen driver {args.driver} | drill starts {args.drill_probability:.0%}",
          flush=True)
    if previous_best is not None:
        best.consider(previous_best, "previous best", lambda: traffic_control(evaluation, previous_best))
    best.consider(initial, "frozen driving baseline", lambda: driving_control(match_field, native_driver))
    if weights is not None:
        best.consider(weights, "warm start", lambda: traffic_control(evaluation, weights))

    initialize, update, get_params = make_trainer(
        training.reset, training.training_step, init_traffic_policy, traffic_policy, task_metrics, summarize,
        args.num_envs, args.rollout_steps, args.epochs, args.minibatches,
        discount=CORAL_DISCOUNT ** DECISION_TICKS, gae_lambda=.95, learning_rate=3e-4, categorical=True,
    )

    def capture(params, key, path):
        best.consider(params, "training checkpoint", lambda: traffic_control(evaluation, params))
        return play_match(match_field, traffic_control(evaluation, params), key, path).describe()

    params = run_training(args, initialize, update, get_params, initial if weights is None else weights,
                          describe, capture, "coral-traffic-")
    best.consider(params, "latest", lambda: traffic_control(evaluation, params))
    if args.final_replay is not None and best.params is not None:
        result = play_match(match_field, traffic_control(evaluation, best.params), best.keys[0], args.final_replay)
        print(f"Recorded {args.final_replay} | {result.describe()}", flush=True)


if __name__ == "__main__":
    main()
