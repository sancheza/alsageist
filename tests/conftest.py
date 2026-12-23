"""Shared pytest fixtures."""

import os

import pytest

from core import system_utils


@pytest.fixture(autouse=True)
def _no_ambient_api_keys(monkeypatch):
    """Keep cloud API keys from the developer's shell out of every test.

    Tests that need a key pass it explicitly, so no test can reach a real service.
    """
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _weather_enabled(monkeypatch):
    """Enable weather lookups (off by default without a location); tests mock the network."""
    monkeypatch.setenv("WEATHER_ENABLED", "true")
    monkeypatch.delenv("WEATHER_LOCATION", raising=False)


@pytest.fixture(autouse=True)
def _no_real_env_file(monkeypatch):
    """Never read the developer's .env, so a failing assertion cannot print a real key."""
    real_env = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    parse = system_utils._parse_env_file_contents

    def parse_unless_real(path):
        if os.path.abspath(path) != real_env:
            parse(path)

    monkeypatch.setattr(system_utils, "_parse_env_file_contents", parse_unless_real)
