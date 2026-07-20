from pathlib import Path

import pytest
import torch
from torch import nn

import car_racing_world_model.train as train_module
from car_racing_world_model.models import LSTMState
from car_racing_world_model.train import ControllerTrainConfig


class RecordingDynamics(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received_states: list[LSTMState | None] = []

    def forward(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        state: LSTMState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, LSTMState]:
        self.received_states.append(state)
        marker = float(len(self.received_states))
        next_state = (
            torch.full((1, latents.shape[0], 1), marker, device=latents.device),
            torch.full((1, latents.shape[0], 1), marker, device=latents.device),
        )
        rewards = torch.zeros(latents.shape[:2], device=latents.device)
        return latents, rewards, next_state


def test_train_controller_carries_and_resets_dynamics_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dynamics = RecordingDynamics()
    monkeypatch.setattr(train_module, "_load_dynamics", lambda *_: dynamics)
    monkeypatch.setattr(train_module, "default_device", lambda: torch.device("cpu"))

    train_module.train_controller(
        ControllerTrainConfig(
            dynamics_checkpoint=tmp_path / "unused.pt",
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
