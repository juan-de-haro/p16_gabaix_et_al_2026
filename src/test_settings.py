"""The sample period is fixed in settings.py and cannot be overridden."""

from datetime import datetime

import pytest

from settings import FIXED_SETTINGS, config


def test_sample_period_comes_from_settings(monkeypatch):
    monkeypatch.delenv("START_DATE", raising=False)
    monkeypatch.delenv("END_DATE", raising=False)
    assert config("START_DATE", cli_vars={}) == FIXED_SETTINGS["START_DATE"]
    assert config("END_DATE", cli_vars={}) == FIXED_SETTINGS["END_DATE"]
    assert FIXED_SETTINGS["START_DATE"] <= FIXED_SETTINGS["END_DATE"]


def test_sample_period_is_2022():
    assert FIXED_SETTINGS["START_DATE"] == datetime(2022, 1, 1)
    assert FIXED_SETTINGS["END_DATE"] == datetime(2022, 12, 31)


@pytest.mark.parametrize("var_name", ["START_DATE", "END_DATE"])
def test_environment_override_is_rejected(monkeypatch, var_name):
    monkeypatch.setenv(var_name, "2024-12-31")
    with pytest.raises(ValueError, match="fixed in src/settings.py"):
        config(var_name, cli_vars={})


@pytest.mark.parametrize("var_name", ["START_DATE", "END_DATE"])
def test_command_line_override_is_rejected(monkeypatch, var_name):
    monkeypatch.delenv(var_name, raising=False)
    with pytest.raises(ValueError, match="command line"):
        config(var_name, cli_vars={var_name: "2024-12-31"})
