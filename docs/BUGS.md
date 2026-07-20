# Known Bugs and Control Failures

This file tracks implementation defects and modeling limitations that can cause
the controller to fail to recover after leaving the track. Increasing the
number of training epochs will not address the highest-priority items by
itself.

## Resolved Bugs

### LSTM state is reset during controller rollouts

Controller training now carries the hidden and cell state returned by
`LatentDynamics` across each imagined rollout and resets it only when a new
controller episode begins. This makes single-step controller calls consistent
with the multi-step sequences used during world-model training.

- Location: `LatentDynamics.forward` in `models.py` and `train_controller` in
  `train.py`.

### Controller rollouts start from an invalid latent state

Controller training now samples the initial state of every imagined episode
from the encoded latent dataset. Rollouts therefore begin from real observed
states instead of an all-zero, out-of-distribution vector.

- Location: `LatentDataset` in `datasets.py` and `train_controller` in
  `train.py`.

### Terminal states are ignored during learning

Latent sequence windows now retain terminal transitions and mark next-latent
targets that are unavailable after termination. `LatentDynamics` predicts a
terminal logit, and controller training stops predicted terminal rollouts while
masking the next-state bootstrap in its Q-learning target.

- Location: `LatentSequenceDataset` in `datasets.py`, `LatentDynamics` in
  `models.py`, and the world-model and controller loops in `train.py`.

## Confirmed Bugs

### Validation split leaks overlapping episode sequences

The sequence dataset creates heavily overlapping windows and then applies a
random item-level train/validation split. Adjacent windows from the same
episode can therefore appear in both sets.

- Impact: validation loss can underestimate generalization error and hide poor
  predictions on unseen tracks and episodes.
- Location: `LatentSequenceDataset` in `datasets.py` and `train_world_model` in
  `train.py`.
- Fix: split by complete episode before constructing sequence windows.

## Modeling Limitations

### Random collection does not demonstrate recovery

The collector samples one of seven actions uniformly and independently at each
frame. This produces broad but incoherent behavior, not examples of steering
back toward the road after a mistake.

- Fix: collect deliberate recovery trajectories, use a scripted or human
  driver, and prioritize states where the world model has high prediction
  error.

### The deployed controller has no temporal context

The Q-network selects an action from a single encoded frame. It cannot directly
infer speed, rotation, steering momentum, or whether the car is moving toward
or away from the road.

- Fix: use stacked frames, a recurrent controller, or explicit motion features.

### Q-learning lacks standard stabilization mechanisms

Controller training uses the same online Q-network for predictions and
bootstrap targets, with no replay buffer or target network.

- Fix: add replay and a periodically updated target network, or use a more
  suitable controller optimization method.

### Action and reward representations are too coarse for recovery

The controller chooses among seven fixed actions, and the unmodified
environment reward gives weak guidance about road contact, heading, and a
successful return to the track.

- Fix: use continuous actions or a richer discrete vocabulary and add recovery
  signals for road contact, heading alignment, forward progress, and excessive
  time on grass.

## Observed Checkpoint Behavior

An inspection of the current checkpoints over 100,000 collected latent states
found that the controller selected plain acceleration for 70.8% of states and
never selected right-and-accelerate. This is evidence of an asymmetric,
collapsed policy rather than a learned recovery strategy. These numbers are
diagnostic observations for the current generated checkpoints and may change
after retraining.

## Recommended Remaining Fix Order

1. Split world-model training and validation data by episode.
2. Add stable controller learning with replay and a target network.
3. Collect coherent recovery trajectories and add temporal policy context.
4. Expand the action space and recovery-specific reward signals.
5. Retrain and compare checkpoints on fixed seeds with explicit recovery tests.
