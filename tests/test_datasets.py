from pathlib import Path

import numpy as np

from car_racing_world_model.datasets import (
    Episode,
    LatentDataset,
    LatentEpisode,
    LatentSequenceDataset,
    load_frame_episode,
    load_latent_episode,
    save_frame_episode,
    save_latent_episode,
    split_latent_episode_paths,
)


def test_frame_episode_round_trip(tmp_path: Path) -> None:
    episode = Episode(
        frames=np.zeros((2, 3, 64, 64), dtype=np.float32),
        actions=np.zeros((2, 3), dtype=np.float32),
        rewards=np.asarray([1.0, 2.0], dtype=np.float32),
        dones=np.asarray([False, True]),
    )
    path = tmp_path / "episode_00000.npz"

    save_frame_episode(path, episode)
    loaded = load_frame_episode(path)

    assert loaded.frames.shape == (2, 3, 64, 64)
    assert loaded.actions.shape == (2, 3)
    assert loaded.dones.tolist() == [False, True]


def test_latent_sequence_dataset_shapes(tmp_path: Path) -> None:
    episode = LatentEpisode(
        latents=np.zeros((5, 32), dtype=np.float32),
        actions=np.zeros((5, 3), dtype=np.float32),
        rewards=np.zeros(5, dtype=np.float32),
        dones=np.asarray([False, False, False, False, True]),
    )
    save_latent_episode(tmp_path / "episode_00000.npz", episode)

    dataset = LatentSequenceDataset(tmp_path, sequence_length=3)
    latents, actions, targets, rewards, dones, target_mask = dataset[-1]

    assert len(dataset) == 3
    assert tuple(latents.shape) == (3, 32)
    assert tuple(actions.shape) == (3, 3)
    assert tuple(targets.shape) == (3, 32)
    assert tuple(rewards.shape) == (3,)
    assert dones.tolist() == [0.0, 0.0, 1.0]
    assert target_mask.tolist() == [True, True, False]
    assert dataset.done_count == 1
    assert dataset.transition_count == 9


def test_latent_episode_round_trip(tmp_path: Path) -> None:
    episode = LatentEpisode(
        latents=np.ones((2, 32), dtype=np.float32),
        actions=np.zeros((2, 3), dtype=np.float32),
        rewards=np.asarray([0.5, -0.5], dtype=np.float32),
        dones=np.asarray([False, True]),
    )
    path = tmp_path / "episode_00000.npz"

    save_latent_episode(path, episode)
    loaded = load_latent_episode(path)

    assert loaded.latents.shape == (2, 32)
    assert loaded.rewards.tolist() == [0.5, -0.5]


def test_latent_dataset_contains_frames_from_all_episodes(tmp_path: Path) -> None:
    for index, value in enumerate((1.0, 2.0)):
        episode = LatentEpisode(
            latents=np.full((2, 4), value, dtype=np.float32),
            actions=np.zeros((2, 3), dtype=np.float32),
            rewards=np.zeros(2, dtype=np.float32),
            dones=np.zeros(2, dtype=bool),
        )
        save_latent_episode(tmp_path / f"episode_{index:05d}.npz", episode)

    dataset = LatentDataset(tmp_path)

    assert len(dataset) == 4
    assert dataset[0].tolist() == [1.0] * 4
    assert dataset[-1].tolist() == [2.0] * 4


def test_split_latent_episode_paths_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    for index in range(10):
        save_latent_episode(
            tmp_path / f"episode_{index:05d}.npz",
            LatentEpisode(
                latents=np.full((2, 4), float(index), dtype=np.float32),
                actions=np.zeros((2, 3), dtype=np.float32),
                rewards=np.zeros(2, dtype=np.float32),
                dones=np.zeros(2, dtype=bool),
            ),
        )

    train_paths, val_paths = split_latent_episode_paths(tmp_path)
    repeated_train_paths, repeated_val_paths = split_latent_episode_paths(tmp_path)

    assert train_paths == repeated_train_paths
    assert val_paths == repeated_val_paths
    assert len(train_paths) == 9
    assert len(val_paths) == 1
    assert set(train_paths).isdisjoint(val_paths)
    assert set(train_paths + val_paths) == set(tmp_path.glob("episode_*.npz"))


def test_split_latent_episode_paths_requires_two_episodes(tmp_path: Path) -> None:
    save_latent_episode(
        tmp_path / "episode_00000.npz",
        LatentEpisode(
            latents=np.zeros((2, 4), dtype=np.float32),
            actions=np.zeros((2, 3), dtype=np.float32),
            rewards=np.zeros(2, dtype=np.float32),
            dones=np.zeros(2, dtype=bool),
        ),
    )

    with np.testing.assert_raises_regex(ValueError, "requires at least two latent episodes"):
        split_latent_episode_paths(tmp_path)
