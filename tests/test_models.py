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

    preds, rewards, done_logits, (hidden, cell) = model(latents, actions)

    assert tuple(preds.shape) == (4, 5, 32)
    assert tuple(rewards.shape) == (4, 5)
    assert tuple(done_logits.shape) == (4, 5)
    assert tuple(hidden.shape) == (1, 4, 16)
    assert tuple(cell.shape) == (1, 4, 16)


def test_latent_dynamics_carried_state_matches_full_sequence() -> None:
    model = LatentDynamics(latent_dim=4, action_dim=3, hidden_dim=8)
    latents = torch.randn(2, 3, 4)
    actions = torch.randn(2, 3, 3)

    full_preds, full_rewards, full_done_logits, _ = model(latents, actions)
    first_preds, first_rewards, first_done_logits, state = model(
        latents[:, :1], actions[:, :1]
    )
    second_preds, second_rewards, second_done_logits, state = model(
        latents[:, 1:2], actions[:, 1:2], state
    )
    third_preds, third_rewards, third_done_logits, _ = model(
        latents[:, 2:], actions[:, 2:], state
    )

    step_preds = torch.cat([first_preds, second_preds, third_preds], dim=1)
    step_rewards = torch.cat([first_rewards, second_rewards, third_rewards], dim=1)
    step_done_logits = torch.cat(
        [first_done_logits, second_done_logits, third_done_logits], dim=1
    )
    torch.testing.assert_close(step_preds, full_preds)
    torch.testing.assert_close(step_rewards, full_rewards)
    torch.testing.assert_close(step_done_logits, full_done_logits)


def test_q_network_shape() -> None:
    model = LatentQNetwork(latent_dim=32, action_count=7)

    q_values = model(torch.zeros(3, 32))

    assert tuple(q_values.shape) == (3, 7)
