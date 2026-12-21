"""
Tests for API key authentication.

Validates:
  - Valid API key returns correct role
  - Invalid API key is rejected
  - Missing key in dev mode returns default role
  - Missing key with auth required raises 401
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from middleware.auth import (
    _hash_key,
    authenticate,
    load_auth_config,
    reload_auth_config,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_auth_config():
    """Reload auth config before and after each test to prevent state bleed."""
    config_path = Path(__file__).resolve().parent.parent / "config" / "api_keys.yaml"
    reload_auth_config(config_path)
    yield
    reload_auth_config(config_path)


@pytest.fixture
def analyst_credentials():
    """Mock credentials for the analyst dev key."""
    creds = MagicMock()
    creds.credentials = "analyst-dev-key"
    return creds


# ── Hash Function Tests ─────────────────────────────────────────────────────

class TestHashKey:
    def test_consistent_hashing(self):
        assert _hash_key("test") == hashlib.sha256(b"test").hexdigest()

    def test_different_keys_different_hashes(self):
        assert _hash_key("key1") != _hash_key("key2")


# ── Authentication Tests ────────────────────────────────────────────────────

class TestAuthentication:
    def test_unauthenticated_dev_mode_returns_default_role(self):
        """With allow_unauthenticated=true, no credentials → default role."""
        role = authenticate(credentials=None)
        assert role == "analyst"

    def test_unauthenticated_production_mode_rejects(self):
        """With FINQA_REQUIRE_AUTH=true, no credentials → 401."""
        from fastapi import HTTPException
        with patch.dict(os.environ, {"FINQA_REQUIRE_AUTH": "true"}):
            with pytest.raises(HTTPException) as exc_info:
                authenticate(credentials=None)
            assert exc_info.value.status_code == 401

    def test_invalid_key_rejected(self):
        """Invalid API key → 401."""
        from fastapi import HTTPException
        creds = MagicMock()
        creds.credentials = "completely-wrong-key"
        with pytest.raises(HTTPException) as exc_info:
            authenticate(credentials=creds)
        assert exc_info.value.status_code == 401

    def test_valid_analyst_key_returns_analyst_role(self, analyst_credentials):
        """Valid analyst dev key → analyst role."""
        role = authenticate(credentials=analyst_credentials)
        assert role == "analyst"


# ── Config Loading Tests ────────────────────────────────────────────────────

class TestConfigLoading:
    def test_loads_config_file(self):
        config = load_auth_config()
        assert "api_keys" in config
        assert config.get("allow_unauthenticated") is True

    def test_missing_config_uses_defaults(self):
        """If config file doesn't exist, use permissive defaults."""
        reload_auth_config(Path("/nonexistent/path.yaml"))
        config = load_auth_config()
        assert config.get("allow_unauthenticated") is True


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
