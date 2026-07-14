import torch

from car_racing_world_model.models import ConvVAE, LatentDynamics, LatentQNetwork


def test_vae_forward_shapes() -> None:
    model = ConvVAE(latent_dim=32)
    batch = torch.zeros(2, 3, 64, 64)

    recon, mu, logvar, z = model(batch)

    assert tuple(recon.shape) == (2, 3, 64, 64)
    assert tuple(mu.shape) == (2, 32)
    assert tuple(logvar.shape) == (2, 32)
    assert tuple(z.shape) == (2, 32)


def test_latent_dynamics_forward_shape() -> None:
    model = LatentDynamics(latent_dim=32, action_dim=3, hidden_dim=16)
    latents = torch.zeros(4, 5, 32)
    actions = torch.zeros(4, 5, 3)

    preds, rewards = model(latents, actions)

    assert tuple(preds.shape) == (4, 5, 32)
    assert tuple(rewards.shape) == (4, 5)


def test_q_network_shape() -> None:
    model = LatentQNetwork(latent_dim=32, action_count=7)

    q_values = model(torch.zeros(3, 32))

    assert tuple(q_values.shape) == (3, 7)
