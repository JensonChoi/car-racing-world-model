from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from car_racing_world_model.actions import DISCRETE_ACTIONS
from car_racing_world_model.device import default_device
from car_racing_world_model.models import ConvVAE, LatentQNetwork
from car_racing_world_model.preprocess import preprocess_observation


@dataclass(frozen=True)
class PolicyInference:
    vae: ConvVAE
    controller: LatentQNetwork
    device: torch.device

    @classmethod
    def load(
        cls,
        vae_checkpoint: Path,
        controller_checkpoint: Path,
        latent_dim: int = 32,
    ) -> PolicyInference:
        device = default_device()
        vae = ConvVAE(latent_dim).to(device)
        vae.load_state_dict(torch.load(vae_checkpoint, map_location=device)["model"])
        vae.eval()

        controller = LatentQNetwork(latent_dim, len(DISCRETE_ACTIONS)).to(device)
        controller.load_state_dict(torch.load(controller_checkpoint, map_location=device)["model"])
        controller.eval()
        return cls(vae=vae, controller=controller, device=device)

    def select_action(self, observation: np.ndarray) -> int:
        frame = preprocess_observation(observation)
        tensor = torch.from_numpy(frame).unsqueeze(0).to(self.device)
        with torch.no_grad():
            latent, _ = self.vae.encode(tensor)
            return int(self.controller(latent).argmax(dim=-1).item())
