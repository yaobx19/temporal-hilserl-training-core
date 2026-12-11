"""Batches from prepared eight-frame trajectory files."""
from pathlib import Path
import pickle
import re

import jax
import numpy as np

from networks import IMAGE_KEYS


def load_episodes(directory):
    paths = sorted(Path(directory).glob("*.pkl"),
                   key=lambda path: [int(part) if part.isdigit() else part
                                     for part in re.split(r"(\d+)", path.name)])
    return {path.name: pickle.loads(path.read_bytes()) for path in paths}


def batch_of(transitions):
    observations = {key: np.stack([item["observations"][key] for item in transitions])
                    for key in ("state", *IMAGE_KEYS)}
    actions = np.stack([item["actions"] for item in transitions])
    return observations, actions


class Replay:
    def __init__(self, episodes, episode_ids):
        self.transitions = [step for episode in episodes.values() for step in episode]
        ids = [episode_ids[name] for name, episode in episodes.items() for _ in episode]
        weights = np.exp2((np.asarray(ids) - max(ids)) / 20.0)
        self.probabilities = weights / weights.sum()

    def sample(self, rng, size):
        indices = rng.choice(len(self.transitions), size, p=self.probabilities)
        steps = [self.transitions[index] for index in indices]
        obs, actions = batch_of(steps)
        next_obs = {key: np.stack([item["next_observations"][key] for item in steps])
                    for key in ("state", *IMAGE_KEYS)}
        return {"observations": obs, "next_observations": next_obs, "actions": actions,
                "rewards": np.asarray([item["rewards"] for item in steps], np.float32),
                "masks": np.asarray([item["masks"] for item in steps], np.float32)}


def mixed_batch(online, expert, rng):
    first, second = online.sample(rng, 32), expert.sample(rng, 32)
    return jax.tree_util.tree_map(lambda left, right: np.concatenate([left, right]), first, second)
