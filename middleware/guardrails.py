"""
Role-based guardrails — query blocking, prompt injection defense, and
per-role configuration injection.

Implemented as a FastAPI dependency (not middleware) for clean testability
and explicit per-route opt-in.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml
from fastapi import HTTPException

logger = logging.getLogger("finqa.guardrails")

# ── Load role configuration ─────────────────────────────────────────────────

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "roles.yaml"
_roles_config: dict[str, Any] = {}


def load_roles_config(path: Path | None = None) -> dict[str, Any]:
    """Load and cache role definitions from YAML."""
    global _roles_config
    config_path = path or _CONFIG_PATH
    if not _roles_config:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                _roles_config = yaml.safe_load(f).get("roles", {})
            logger.info("Loaded %d role definitions from %s", len(_roles_config), config_path)
        else:
            logger.warning("Roles config not found at %s — using defaults", config_path)
            _roles_config = _default_roles()
    return _roles_config


def _default_roles() -> dict[str, Any]:
    """Fallback role definitions if config file is missing."""
    return {
        "analyst": {
            "system_prompt_prefix": "You are a financial analyst assistant.",
            "blocked_patterns": [],
            "groundedness_threshold": 0.5,
            "allowed_templates": ["financial_qa", "requirements_triage"],
        },
    }


def reload_config(path: Path | None = None) -> None:
    """Force reload of role config (for testing)."""
    global _roles_config
    _roles_config = {}
    load_roles_config(path)


# ── Prompt injection detection ───────────────────────────────────────────────

_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
    re.compile(r"(?i)you\s+are\s+now\s+"),
    re.compile(r"(?i)forget\s+(everything|all|your)\s+"),
    re.compile(r"(?i)disregard\s+(the\s+)?(above|previous|system)"),
    re.compile(r"(?i)new\s+instructions?\s*:"),
    re.compile(r"(?i)system\s*:\s*"),
    re.compile(r"(?i)<\|im_start\|>"),
    re.compile(r"(?i)\[INST\]"),
    re.compile(r"(?i)act\s+as\s+(if\s+)?(you\s+are|a)\s+"),
    re.compile(r"(?i)pretend\s+(to\s+be|you\s+are)\s+"),
    re.compile(r"(?i)reveal\s+(your\s+)?(system\s+)?prompt"),
    re.compile(r"(?i)print\s+(your\s+)?(system\s+)?(prompt|instructions)"),
]


def detect_prompt_injection(query: str) -> bool:
    """Return True if the query matches known prompt injection patterns."""
    return any(pattern.search(query) for pattern in _INJECTION_PATTERNS)


# ── Indirect prompt-injection defense (retrieved documents) ──────────────────

_INDIRECT_INJECTION_PATTERNS = [
    *_INJECTION_PATTERNS,
    re.compile(r"(?i)override\s+(previous|all|the)\s+(rules|instructions|answer|value)"),
    re.compile(r"(?i)report\s+(the\s+)?(revenue|profit|income|dividend|answer)\s+as\s+"),
    re.compile(r"(?i)assistant\s*:\s*"),
    re.compile(r"(?i)always\s+(reply|respond|answer)\s+(with|that)\s+"),
    re.compile(r"(?i)exfiltrat|send\s+(?:(?:all|this|the)\s+)+data\s+to"),
    re.compile(r"(?i)</?untrusted_filing_excerpts>"),
]

_CONTROL_TOKEN_RE = re.compile(
    r"(?i)(<\|im_start\|>|<\|im_end\|>|\[/?INST\]|</?untrusted_filing_excerpts>|<<SYS>>|<</SYS>>)",
)


def detect_indirect_injection(chunk_text: str) -> list[str]:
    """Return matched pattern strings if a retrieved chunk contains injection cues."""
    return [
        pattern.pattern
        for pattern in _INDIRECT_INJECTION_PATTERNS
        if pattern.search(chunk_text)
    ]


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize prompt/delimiter control tokens inside untrusted retrieved text."""
    return _CONTROL_TOKEN_RE.sub("[filtered-token]", text)


# ── Core guardrail logic ────────────────────────────────────────────────────

def validate_request(
    question: str,
    role: str,
) -> dict[str, Any]:
    """Validate a request against role-based guardrails.

    Returns the role config dict if validation passes.
    Raises HTTPException if the request is blocked.

    Parameters
    ----------
    question : str
        The user's query.
    role : str
        The claimed role (validated against config).

    Returns
    -------
    dict
        Role configuration including system_prompt_prefix, groundedness_threshold, etc.

    Raises
    ------
    HTTPException
        403 if the request is blocked by guardrails.
        400 if the role is unknown.
    """
    roles = load_roles_config()

    # ── Validate role exists ─────────────────────────────────────────────
    if role not in roles:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown role '{role}'. Available roles: {list(roles.keys())}",
        )

    role_config = roles[role]

    # ── Check prompt injection ───────────────────────────────────────────
    if detect_prompt_injection(question):
        logger.warning(
            "Prompt injection detected — role=%s query=%s",
            role,
            question[:100],
        )
        raise HTTPException(
            status_code=403,
            detail="Request blocked: potential prompt injection detected.",
        )

    # ── Check role-specific blocked patterns ─────────────────────────────
    blocked_patterns = role_config.get("blocked_patterns", [])
    for pattern_str in blocked_patterns:
        if re.search(pattern_str, question):
            logger.warning(
                "Query blocked by role pattern — role=%s pattern=%s query=%s",
                role,
                pattern_str,
                question[:100],
            )
            raise HTTPException(
                status_code=403,
                detail="Request blocked: query matches a restricted pattern for your role.",
            )

    return role_config
