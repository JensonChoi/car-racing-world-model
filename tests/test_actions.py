import numpy as np
import pytest

from car_racing_world_model.actions import ACTION_LABELS, DISCRETE_ACTIONS, action_from_index, action_label


def test_action_from_index_is_valid_continuous_action() -> None:
    action = action_from_index(3)

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert -1.0 <= float(action[0]) <= 1.0
    assert 0.0 <= float(action[1]) <= 1.0
    assert 0.0 <= float(action[2]) <= 1.0


def test_action_from_index_rejects_invalid_index() -> None:
    with pytest.raises(IndexError):
        action_from_index(len(DISCRETE_ACTIONS))


def test_action_labels_match_action_vocabulary() -> None:
    assert len(ACTION_LABELS) == len(DISCRETE_ACTIONS)
    assert action_label(3) == "Accelerate"

    with pytest.raises(IndexError):
        action_label(len(DISCRETE_ACTIONS))
