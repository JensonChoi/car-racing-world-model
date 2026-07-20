# Known Bugs and Control Failures

This file tracks implementation defects and modeling limitations that can cause
the controller to fail to recover after leaving the track. Increasing the
number of training epochs will not address the highest-priority items by
itself.

## Confirmed Bugs

### LSTM state is reset during controller rollouts

The world model is trained on multi-step sequences, but controller training
invokes it with a sequence length of one for every imagined step. The
`LatentDynamics` interface does not accept or return an LSTM hidden state, so
the hidden state is reset to zero on every call.

- Impact: the controller trains against dynamics that differ from those used
  during world-model training and cannot preserve velocity or motion context.
- Location: `LatentDynamics.forward` in `models.py` and `train_controller` in
  `train.py`.
- Fix: accept and return the recurrent hidden state and carry it across a
  rollout, or replace the recurrent model with a consistently trained
  single-step model.

### Controller rollouts start from an invalid latent state

Every imagined controller episode starts from an all-zero latent vector rather
than a latent encoded from a real observation or sampled from the latent
dataset.

- Impact: the controller primarily learns from recursively predicted,
  out-of-distribution states. Model error compounds as each prediction becomes
  the next input.
- Location: `train_controller` in `train.py`.
- Fix: seed rollouts from real episode latents, including on-track, off-track,
  and recovery states, and limit rollout length according to measured model
  accuracy.

### Terminal states are ignored during learning

Collection stores `dones`, but `LatentSequenceDataset` does not return them and
controller training always bootstraps with the value of the next state.

- Impact: terminal states are treated as if future rewards remain available,
  which produces incorrect Q-learning targets and permits imagined rollouts to
  continue past episode boundaries.
- Location: `LatentSequenceDataset` in `datasets.py` and `train_controller` in
  `train.py`.
- Fix: train a terminal predictor or propagate recorded terminal flags, stop
  rollouts at terminal states, and mask the bootstrap term in Q targets.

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

## Recommended Fix Order

1. Preserve LSTM hidden state during imagined rollouts.
2. Start rollouts from real latent states and handle terminal states correctly.
3. Split world-model training and validation data by episode.
4. Add stable controller learning with replay and a target network.
5. Collect coherent recovery trajectories and add temporal policy context.
6. Expand the action space and recovery-specific reward signals.
7. Retrain and compare checkpoints on fixed seeds with explicit recovery tests.
