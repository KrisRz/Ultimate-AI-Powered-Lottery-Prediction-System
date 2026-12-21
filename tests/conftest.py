"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _not_inside_actions(monkeypatch):
    """collect.yml runs this suite inside GitHub Actions, where
    GITHUB_ACTIONS=true makes an unconfigured SMTP sender a failure
    (`notify.undelivered`). Tests stub the sender with functions that return
    None, so without this every mail test would fail on the collector and pass
    on a laptop. A test that wants the Actions behaviour sets the variable."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
