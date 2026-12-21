"""
API key authentication — maps bearer tokens to roles.

Lightweight key-based auth suitable for a portfolio/internal service.
Keys are stored as SHA-256 hashes in config/api_keys.yaml.

In development mode (allow_unauthenticated=true), requests without an
Authorization header are allowed with a default role.  In production,
set FINQA_REQUIRE_AUTH=true to enforce authentication.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import yaml
from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logger = logging.getLogger("finqa.auth")

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "api_keys.yaml"
_auth_config: dict[str, Any] = {}

# HTTPBearer with auto_error=False so we can handle missing tokens ourselves
_security = HTTPBearer(auto_error=False)


def load_auth_config(path: Path | None = None) -> dict[str, Any]:
    """Load and cache API key configuration."""
    global _auth_config
    config_path = path or _CONFIG_PATH
    if not _auth_config:
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                _auth_config = yaml.safe_load(f) or {}
            logger.info("Loaded auth config from %s", config_path)
        else:
            logger.warning("Auth config not found at %s", config_path)
            _auth_config = {
                "allow_unauthenticated": True,
                "default_role_when_unauthenticated": "analyst",
            }
    return _auth_config


def reload_auth_config(path: Path | None = None) -> None:
    """Force reload (for testing)."""
    global _auth_config
    _auth_config = {}
    load_auth_config(path)


def _require_auth() -> bool:
    """Check whether authentication is enforced."""
    env_flag = os.environ.get("FINQA_REQUIRE_AUTH", "").lower()
    if env_flag in ("true", "1", "yes"):
        return True
    config = load_auth_config()
    return not config.get("allow_unauthenticated", True)


def _hash_key(plaintext: str) -> str:
    """SHA-256 hash of a plaintext API key."""
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def authenticate(
    credentials: HTTPAuthorizationCredentials | None = Security(_security),
) -> str:
    """FastAPI dependency that validates the bearer token and returns the role.

    Usage::

        @app.post("/answer")
        def answer_question(role: str = Depends(authenticate)):
            ...

    Returns
    -------
    str
        The role associated with the provided API key.

    Raises
    ------
    HTTPException
        401 if authentication is required and no valid key is provided.
    """
    config = load_auth_config()
    api_keys = config.get("api_keys", {})

    # ── No credentials provided ──────────────────────────────────────────
    if credentials is None:
        if _require_auth():
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Provide a Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # Development mode — return default role
        default_role = config.get("default_role_when_unauthenticated", "analyst")
        logger.debug("Unauthenticated request — using default role: %s", default_role)
        return default_role

    # ── Validate the provided key ────────────────────────────────────────
    key_hash = _hash_key(credentials.credentials)
    key_entry = api_keys.get(key_hash)

    if key_entry is None:
        logger.warning("Invalid API key attempted")
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    role = key_entry.get("role", "public")
    logger.info("Authenticated request — role: %s", role)
    return role
