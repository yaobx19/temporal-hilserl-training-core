"""Train the temporal policy with SFT, then continue with two-pool SAC."""
import argparse
from pathlib import Path
import pickle

from flax import serialization
import jax
import numpy as np

from data import Replay, batch_of, load_episodes, mixed_batch
from learner import ADAM, MODEL, create_learner, sac_step, sft_step
from networks import log_probability


def initial_params(observations, actions, seed):
    return MODEL.init(jax.random.PRNGKey(seed), observations, actions)["params"]


def train_sft(args):
    episodes = load_episodes(args.train)
    validation = load_episodes(args.validation)
    samples = [step for episode in episodes.values() for step in episode]
    observations, actions = batch_of(samples[:1])
    params = initial_params(observations, actions, args.seed)
    pretrained = pickle.loads(Path(args.backbone).read_bytes())
    params["encoder"]["backbone"] = {name: pretrained[name]
                                      for name in params["encoder"]["backbone"]}
    optimizer = ADAM.init(params)
    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)

    @jax.jit
    def validation_nll(params, obs, actions):
        mean, std = MODEL.apply({"params": params}, obs, method=MODEL.actor)
        return -log_probability(mean, std, actions).mean()

    def evaluate(params):
        losses = []
        for episode in validation.values():
            total = 0.0
            for start in range(0, len(episode), args.batch_size):
                chunk = episode[start:start + args.batch_size]
                obs, actions = batch_of(chunk)
                total += float(validation_nll(params, obs, actions)) * len(chunk)
            losses.append(total / len(episode))
        return float(np.mean(losses))

    best, best_epoch = float("inf"), 0
    for epoch in range(args.epochs + 1):
        if epoch:
            indices = rng.permutation(len(samples))
            for start in range(0, len(samples), args.batch_size):
                selected = indices[start:start + args.batch_size]
                if len(selected) < args.batch_size:
                    selected = np.r_[selected, rng.choice(len(samples), args.batch_size - len(selected))]
                obs, actions = batch_of([samples[index] for index in selected])
                key, update_key = jax.random.split(key)
                params, optimizer, loss = sft_step(params, optimizer, obs, actions, update_key)
        nll = evaluate(params)
        print(f"epoch={epoch} validation_nll={nll:.6f}", flush=True)
        if nll < best:
            best, best_epoch = nll, epoch
            Path(args.output).write_bytes(serialization.to_bytes(jax.device_get(params)))
        if epoch - best_epoch >= 15:
            break


def train_rl(args):
    online_episodes = load_episodes(args.online)
    online_ids = {name: index for index, name in enumerate(online_episodes, 1)}
    online = Replay(online_episodes, online_ids)
    if len(online.transitions) < 100:
        raise ValueError("RL needs at least 100 valid online transitions")
    expert_episodes = load_episodes(args.expert)
    expert_ids = {name: index for index, name in enumerate(expert_episodes, 1 - len(expert_episodes))}
    if args.interventions:
        human = load_episodes(args.interventions)
        expert_episodes = {**expert_episodes, **human}
        expert_ids.update({name: online_ids[name] for name in human})
    expert = Replay(expert_episodes, expert_ids)
    observations, actions = batch_of(online.transitions[:1])
    params = initial_params(observations, actions, args.seed)
    sft = serialization.from_bytes(params, Path(args.sft).read_bytes())
    params = {**params, "encoder": sft["encoder"], "actor_head": sft["actor_head"]}
    learner = create_learner(params, jax.random.PRNGKey(args.seed))
    rng = np.random.default_rng(args.seed)
    for step in range(args.steps):
        warming = step < 1000
        for update in range(1 if warming else 2):
            batch = mixed_batch(online, expert, rng)
            learner, metrics = sac_step(learner, batch, critic_only=warming or update == 0,
                                        freeze_encoder=warming)
        if step % 100 == 0:
            print(f"update={step} " + " ".join(f"{name}={float(value):.6f}"
                                               for name, value in metrics.items()), flush=True)
    Path(args.output).write_bytes(serialization.to_bytes(jax.device_get(learner)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    sft = commands.add_parser("sft")
    sft.add_argument("--train", required=True)
    sft.add_argument("--validation", required=True)
    sft.add_argument("--backbone", required=True, help="Local ImageNet ResNet10 parameter pickle")
    sft.add_argument("--epochs", type=int, default=100)
    sft.add_argument("--batch-size", type=int, default=32)
    rl = commands.add_parser("rl")
    rl.add_argument("--online", required=True)
    rl.add_argument("--expert", required=True)
    rl.add_argument("--interventions")
    rl.add_argument("--sft", required=True)
    rl.add_argument("--steps", type=int, default=10000)
    for command in (sft, rl):
        command.add_argument("--output", required=True)
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    (train_sft if args.mode == "sft" else train_rl)(args)


if __name__ == "__main__":
    main()
