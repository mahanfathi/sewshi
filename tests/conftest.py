import pytest

from sewshi import system


@pytest.fixture(autouse=True)
def isolated_server(monkeypatch, tmp_path):
    """Keep the developer's real tailnet name and credentials out of tests and child shells."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(system, "ENV_FILE", tmp_path / ".config/sewshi/sewshi.env")
    monkeypatch.setenv("SEWSHI_API_KEY", "test-only-marker")
    monkeypatch.setenv("SEWSHI_HOSTNAME", "spark.example.com")
