import numpy as np

from car_racing_world_model.preprocess import preprocess_observation, to_uint8_hwc


def test_preprocess_observation_shape_and_range() -> None:
    obs = np.zeros((96, 96, 3), dtype=np.uint8)
    obs[..., 0] = 255

    frame = preprocess_observation(obs)

    assert frame.shape == (3, 64, 64)
    assert frame.dtype == np.float32
    assert frame.min() >= 0.0
    assert frame.max() <= 1.0


def test_to_uint8_hwc_converts_chw() -> None:
    frame = np.ones((3, 64, 64), dtype=np.float32)

    image = to_uint8_hwc(frame)

    assert image.shape == (64, 64, 3)
    assert image.dtype == np.uint8
    assert image.max() == 255
