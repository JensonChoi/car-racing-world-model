import random

import pytest
import torch

from car_racing_world_model.replay import ReplayBuffer


def add_transition(buffer: ReplayBuffer, value: float, done: bool = False) -> None:
    buffer.add(
        latent=torch.full((2,), value),
        action=int(value),
        reward=torch.tensor(value + 0.5),
        next_latent=torch.full((2,), value + 1.0),
        done=torch.tensor(done),
    )


def test_replay_buffer_samples_transition_batches() -> None:
    buffer = ReplayBuffer(capacity=3, latent_dim=2)
    add_transition(buffer, 0.0)
    add_transition(buffer, 1.0, done=True)

    batch = buffer.sample(2, random.Random(0), torch.device("cpu"))

    assert tuple(batch.latents.shape) == (2, 2)
    assert tuple(batch.next_latents.shape) == (2, 2)
    assert sorted(batch.actions.tolist()) == [0, 1]
    assert sorted(batch.dones.tolist()) == [False, True]


def test_replay_buffer_overwrites_oldest_transition() -> None:
    buffer = ReplayBuffer(capacity=2, latent_dim=2)
    add_transition(buffer, 0.0)
    add_transition(buffer, 1.0)
    add_transition(buffer, 2.0)

    batch = buffer.sample(2, random.Random(0), torch.device("cpu"))

    assert len(buffer) == 2
    assert sorted(batch.actions.tolist()) == [1, 2]


def test_replay_buffer_rejects_oversized_sample() -> None:
    buffer = ReplayBuffer(capacity=2, latent_dim=2)
    add_transition(buffer, 0.0)

    with pytest.raises(ValueError, match="cannot sample 2 transitions from replay size 1"):
        buffer.sample(2, random.Random(0), torch.device("cpu"))
