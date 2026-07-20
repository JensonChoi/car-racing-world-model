from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import car_racing_world_model.train as train_module
from car_racing_world_model.datasets import LatentEpisode, save_latent_episode
from car_racing_world_model.models import LSTMState
from car_racing_world_model.train import ControllerTrainConfig


class RecordingDynamics(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received_states: list[LSTMState | None] = []
        self.received_latents: list[torch.Tensor] = []

    def forward(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        state: LSTMState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, LSTMState]:
        self.received_states.append(state)
        self.received_latents.append(latents.detach().clone())
        marker = float(len(self.received_states))
        next_state = (
            torch.full((1, latents.shape[0], 1), marker, device=latents.device),
            torch.full((1, latents.shape[0], 1), marker, device=latents.device),
        )
        rewards = torch.zeros(latents.shape[:2], device=latents.device)
        return latents, rewards, next_state


def test_train_controller_uses_real_latents_and_carries_dynamics_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dynamics = RecordingDynamics()
    monkeypatch.setattr(train_module, "_load_dynamics", lambda *_: dynamics)
    monkeypatch.setattr(train_module, "default_device", lambda: torch.device("cpu"))
    save_latent_episode(
        tmp_path / "latents" / "episode_00000.npz",
        LatentEpisode(
            latents=np.asarray([[1.0] * 4, [2.0] * 4], dtype=np.float32),
            actions=np.zeros((2, 3), dtype=np.float32),
            rewards=np.zeros(2, dtype=np.float32),
            dones=np.asarray([False, True]),
        ),
    )

    train_module.train_controller(
        ControllerTrainConfig(
            dynamics_checkpoint=tmp_path / "unused.pt",
            data_dir=tmp_path / "latents",
            checkpoint_dir=tmp_path,
            episodes=2,
            max_steps=2,
            latent_dim=4,
        )
    )

    assert dynamics.received_states[0] is None
    assert dynamics.received_states[1] is not None
    assert dynamics.received_states[1][0].item() == 1.0
    assert dynamics.received_states[2] is None
    assert dynamics.received_states[3] is not None
    assert dynamics.received_states[3][0].item() == 3.0
    for episode_start in (0, 2):
        initial_latent = dynamics.received_latents[episode_start]
        assert initial_latent.unique().item() in (1.0, 2.0)
        torch.testing.assert_close(dynamics.received_latents[episode_start + 1], initial_latent)


def test_train_controller_rejects_wrong_latent_dimension(tmp_path: Path) -> None:
    save_latent_episode(
        tmp_path / "latents" / "episode_00000.npz",
        LatentEpisode(
            latents=np.zeros((1, 3), dtype=np.float32),
            actions=np.zeros((1, 3), dtype=np.float32),
            rewards=np.zeros(1, dtype=np.float32),
            dones=np.zeros(1, dtype=bool),
        ),
    )

    with pytest.raises(ValueError, match="latent dataset has dimension 3, expected 4"):
        train_module.train_controller(
            ControllerTrainConfig(
                dynamics_checkpoint=tmp_path / "unused.pt",
                data_dir=tmp_path / "latents",
                checkpoint_dir=tmp_path,
                episodes=1,
                latent_dim=4,
            )
        )
