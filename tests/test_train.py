from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import car_racing_world_model.train as train_module
from car_racing_world_model.datasets import LatentEpisode, save_latent_episode
from car_racing_world_model.models import LSTMState, LatentDynamics
from car_racing_world_model.train import ControllerTrainConfig, DynamicsTrainConfig


class RecordingDynamics(nn.Module):
    def __init__(self, predict_done: bool = False) -> None:
        super().__init__()
        self.predict_done = predict_done
        self.received_states: list[LSTMState | None] = []
        self.received_latents: list[torch.Tensor] = []

    def forward(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        state: LSTMState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, LSTMState]:
        self.received_states.append(state)
        self.received_latents.append(latents.detach().clone())
        marker = float(len(self.received_states))
        next_state = (
            torch.full((1, latents.shape[0], 1), marker, device=latents.device),
            torch.full((1, latents.shape[0], 1), marker, device=latents.device),
        )
        rewards = torch.zeros(latents.shape[:2], device=latents.device)
        done_logit = 10.0 if self.predict_done else -10.0
        dones = torch.full(latents.shape[:2], done_logit, device=latents.device)
        return latents, rewards, dones, next_state


def save_test_latents(root: Path) -> None:
    save_latent_episode(
        root / "episode_00000.npz",
        LatentEpisode(
            latents=np.asarray([[1.0] * 4, [2.0] * 4], dtype=np.float32),
            actions=np.zeros((2, 3), dtype=np.float32),
            rewards=np.zeros(2, dtype=np.float32),
            dones=np.asarray([False, True]),
        ),
    )


def test_train_controller_uses_real_latents_and_carries_dynamics_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dynamics = RecordingDynamics()
    monkeypatch.setattr(train_module, "_load_dynamics", lambda *_: dynamics)
    monkeypatch.setattr(train_module, "default_device", lambda: torch.device("cpu"))
    save_test_latents(tmp_path / "latents")

    checkpoint_path = train_module.train_controller(
        ControllerTrainConfig(
            dynamics_checkpoint=tmp_path / "unused.pt",
            data_dir=tmp_path / "latents",
            checkpoint_dir=tmp_path,
            episodes=2,
            max_steps=2,
            latent_dim=4,
            replay_capacity=8,
            replay_warmup=2,
            batch_size=2,
            target_update_interval=1,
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
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["training"]["updates"] == 3
    assert np.isfinite(checkpoint["training"]["mean_abs_q"])


def test_controller_target_uses_double_dqn_and_masks_terminal_bootstrap() -> None:
    rewards = torch.tensor([2.0, 2.0])
    online_next_q_values = torch.tensor([[4.0, 10.0], [4.0, 10.0]])
    target_next_q_values = torch.tensor([[100.0, 6.0], [100.0, 6.0]])
    dones = torch.tensor([True, False])

    target = train_module._controller_target(
        rewards, online_next_q_values, target_next_q_values, dones, gamma=0.5
    )

    torch.testing.assert_close(target, torch.tensor([2.0, 5.0]))


def test_controller_config_rejects_replay_warmup_smaller_than_batch() -> None:
    config = ControllerTrainConfig(batch_size=64, replay_warmup=32)

    with pytest.raises(ValueError, match="batch_size <= replay_warmup <= replay_capacity"):
        train_module._validate_controller_config(config)


def test_train_controller_stops_rollout_on_predicted_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dynamics = RecordingDynamics(predict_done=True)
    monkeypatch.setattr(train_module, "_load_dynamics", lambda *_: dynamics)
    monkeypatch.setattr(train_module, "default_device", lambda: torch.device("cpu"))
    save_test_latents(tmp_path / "latents")

    train_module.train_controller(
        ControllerTrainConfig(
            dynamics_checkpoint=tmp_path / "unused.pt",
            data_dir=tmp_path / "latents",
            checkpoint_dir=tmp_path,
            episodes=2,
            max_steps=5,
            latent_dim=4,
        )
    )

    assert len(dynamics.received_states) == 2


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


def test_train_world_model_saves_terminal_predictor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_module, "default_device", lambda: torch.device("cpu"))
    for episode_index in range(2):
        save_latent_episode(
            tmp_path / "latents" / f"episode_{episode_index:05d}.npz",
            LatentEpisode(
                latents=np.zeros((5, 4), dtype=np.float32),
                actions=np.zeros((5, 3), dtype=np.float32),
                rewards=np.zeros(5, dtype=np.float32),
                dones=np.asarray([False, False, False, False, True]),
            ),
        )

    checkpoint_path = train_module.train_world_model(
        DynamicsTrainConfig(
            data_dir=tmp_path / "latents",
            checkpoint_dir=tmp_path,
            epochs=1,
            batch_size=2,
            sequence_length=2,
            latent_dim=4,
            hidden_dim=8,
        )
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    assert "done_head.weight" in checkpoint["model"]
    loaded = train_module._load_dynamics(checkpoint_path, latent_dim=4)
    assert isinstance(loaded, LatentDynamics)


def test_load_dynamics_rejects_checkpoint_without_terminal_predictor(tmp_path: Path) -> None:
    model = LatentDynamics(latent_dim=4, hidden_dim=8)
    state = {
        name: value
        for name, value in model.state_dict().items()
        if not name.startswith("done_head.")
    }
    checkpoint_path = tmp_path / "legacy.pt"
    torch.save({"model": state, "hidden_dim": 8}, checkpoint_path)

    with pytest.raises(ValueError, match="does not include terminal prediction"):
        train_module._load_dynamics(checkpoint_path, latent_dim=4)
