from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReplayBatch:
    latents: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_latents: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int, latent_dim: int) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.latents = torch.empty(capacity, latent_dim, dtype=torch.float32)
        self.actions = torch.empty(capacity, dtype=torch.long)
        self.rewards = torch.empty(capacity, dtype=torch.float32)
        self.next_latents = torch.empty(capacity, latent_dim, dtype=torch.float32)
        self.dones = torch.empty(capacity, dtype=torch.bool)
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        latent: torch.Tensor,
        action: int,
        reward: torch.Tensor,
        next_latent: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        self.latents[self.position].copy_(latent.detach().reshape(-1).to(device="cpu"))
        self.actions[self.position] = action
        self.rewards[self.position] = reward.detach().item()
        self.next_latents[self.position].copy_(
            next_latent.detach().reshape(-1).to(device="cpu")
        )
        self.dones[self.position] = bool(done.detach().item())
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: random.Random, device: torch.device
    ) -> ReplayBatch:
        if batch_size > self.size:
            raise ValueError(f"cannot sample {batch_size} transitions from replay size {self.size}")
        indices = torch.tensor(rng.sample(range(self.size), batch_size), dtype=torch.long)
        return ReplayBatch(
            latents=self.latents[indices].to(device),
            actions=self.actions[indices].to(device),
            rewards=self.rewards[indices].to(device),
            next_latents=self.next_latents[indices].to(device),
            dones=self.dones[indices].to(device),
        )
