from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Episode:
    frames: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray


@dataclass(frozen=True)
class LatentEpisode:
    latents: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray


def save_frame_episode(path: Path, episode: Episode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=episode.frames.astype(np.float32),
        actions=episode.actions.astype(np.float32),
        rewards=episode.rewards.astype(np.float32),
        dones=episode.dones.astype(bool),
    )


def load_frame_episode(path: Path) -> Episode:
    with np.load(path) as data:
        return Episode(
            frames=data["frames"].astype(np.float32),
            actions=data["actions"].astype(np.float32),
            rewards=data["rewards"].astype(np.float32),
            dones=data["dones"].astype(bool),
        )


def save_latent_episode(path: Path, episode: LatentEpisode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        latents=episode.latents.astype(np.float32),
        actions=episode.actions.astype(np.float32),
        rewards=episode.rewards.astype(np.float32),
        dones=episode.dones.astype(bool),
    )


def load_latent_episode(path: Path) -> LatentEpisode:
    with np.load(path) as data:
        return LatentEpisode(
            latents=data["latents"].astype(np.float32),
            actions=data["actions"].astype(np.float32),
            rewards=data["rewards"].astype(np.float32),
            dones=data["dones"].astype(bool),
        )


def frame_episode_paths(root: Path) -> list[Path]:
    return sorted(root.glob("episode_*.npz"))


def latent_episode_paths(root: Path) -> list[Path]:
    return sorted(root.glob("episode_*.npz"))


def split_latent_episode_paths(
    root: Path, validation_fraction: float = 0.1, seed: int = 0
) -> tuple[list[Path], list[Path]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    paths = latent_episode_paths(root)
    if not paths:
        raise FileNotFoundError(f"no latent episodes found in {root}")
    if len(paths) == 1:
        raise ValueError("world-model training requires at least two latent episodes")
    rng = np.random.default_rng(seed)
    shuffled = [paths[index] for index in rng.permutation(len(paths))]
    validation_size = min(len(paths) - 1, max(1, int(validation_fraction * len(paths))))
    return sorted(shuffled[validation_size:]), sorted(shuffled[:validation_size])


class FrameDataset(Dataset[torch.Tensor]):
    def __init__(self, root: Path, limit_frames: int | None = None) -> None:
        paths = frame_episode_paths(root)
        if not paths:
            raise FileNotFoundError(f"no frame episodes found in {root}")
        frames = [load_frame_episode(path).frames for path in paths]
        array = np.concatenate(frames, axis=0)
        if limit_frames is not None:
            array = array[:limit_frames]
        self.frames = torch.from_numpy(array.astype(np.float32))

    def __len__(self) -> int:
        return int(self.frames.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.frames[index]


class LatentDataset(Dataset[torch.Tensor]):
    def __init__(self, root: Path) -> None:
        paths = latent_episode_paths(root)
        if not paths:
            raise FileNotFoundError(f"no latent episodes found in {root}")
        latents = [load_latent_episode(path).latents for path in paths]
        self.latents = torch.from_numpy(np.concatenate(latents, axis=0).astype(np.float32))

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.latents[index]


class LatentSequenceDataset(
    Dataset[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]
):
    def __init__(self, source: Path | Sequence[Path], sequence_length: int = 8) -> None:
        self.items: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        self.done_count = 0
        self.transition_count = 0
        paths = latent_episode_paths(source) if isinstance(source, Path) else sorted(source)
        if not paths:
            raise FileNotFoundError(f"no latent episodes found in {source}")
        for path in paths:
            episode = load_latent_episode(path)
            length = min(
                len(episode.latents),
                len(episode.actions),
                len(episode.rewards),
                len(episode.dones),
            )
            for start in range(0, max(0, length - sequence_length + 1)):
                end = start + sequence_length
                latents = episode.latents[start:end]
                targets = np.zeros_like(latents)
                target_mask = np.zeros(sequence_length, dtype=bool)
                valid_targets = min(sequence_length, len(episode.latents) - start - 1)
                if valid_targets > 0:
                    targets[:valid_targets] = episode.latents[start + 1 : start + 1 + valid_targets]
                    target_mask[:valid_targets] = True
                dones = episode.dones[start:end]
                self.items.append(
                    (
                        latents,
                        episode.actions[start:end],
                        targets,
                        episode.rewards[start:end],
                        dones,
                        target_mask,
                    )
                )
                self.done_count += int(np.count_nonzero(dones))
                self.transition_count += len(dones)
        if not self.items:
            raise ValueError("latent episodes are too short for requested sequence length")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        latents, actions, targets, rewards, dones, target_mask = self.items[index]
        return (
            torch.from_numpy(latents.astype(np.float32)),
            torch.from_numpy(actions.astype(np.float32)),
            torch.from_numpy(targets.astype(np.float32)),
            torch.from_numpy(rewards.astype(np.float32)),
            torch.from_numpy(dones.astype(np.float32)),
            torch.from_numpy(target_mask),
        )
