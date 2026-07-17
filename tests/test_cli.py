import pytest

from car_racing_world_model import cli


@pytest.mark.parametrize(
    "main",
    [
        cli.collect_data_main,
        cli.train_vae_main,
        cli.encode_dataset_main,
        cli.train_world_model_main,
        cli.train_controller_main,
        cli.evaluate_main,
        cli.demo_main,
    ],
)
def test_cli_help_exits_cleanly(main, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["cmd", "--help"])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 0
