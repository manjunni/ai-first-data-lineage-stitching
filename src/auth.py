"""Configured local authentication and role hierarchy for lineage review."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from config.settings import settings

ROLE_RANK = {
    "Analyst": 1,
    "SME": 2,
    "Domain Steward": 3,
    "Data Owner": 4,
}
MIN_PUBLISH_ROLE_RANK = ROLE_RANK["Data Owner"]


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: str


def _users() -> dict:
    if not settings.lineage_users_json:
        return {}
    try:
        users = json.loads(settings.lineage_users_json)
    except json.JSONDecodeError as exc:
        raise ValueError("LINEAGE_USERS_JSON must contain valid JSON") from exc
    if not isinstance(users, dict):
        raise ValueError("LINEAGE_USERS_JSON must be a JSON object")
    return users


def authenticate(username: str, password: str) -> AuthenticatedUser | None:
    record = _users().get(username.strip())
    if not isinstance(record, dict):
        return None
    configured_password = str(record.get("password", ""))
    role = str(record.get("role", ""))
    if not hmac.compare_digest(configured_password, password) or role not in ROLE_RANK:
        return None
    return AuthenticatedUser(username=username.strip(), role=role)


def role_can_review(actor_role: str, current_reviewer_role: str | None) -> bool:
    if actor_role not in ROLE_RANK:
        return False
    if not current_reviewer_role:
        return True
    return ROLE_RANK[actor_role] >= ROLE_RANK.get(current_reviewer_role, 0)


def role_can_publish(role: str | None) -> bool:
    """Return whether a role is authorized to approve publishable lineage."""
    return bool(role and ROLE_RANK.get(role, 0) >= MIN_PUBLISH_ROLE_RANK)


def role_for_user(username: str | None) -> str | None:
    if not username:
        return None
    record = _users().get(username.strip())
    role = record.get("role") if isinstance(record, dict) else None
    return role if role in ROLE_RANK else None


# ---------------------------------------------------------------------------
# Signed session tokens: /auth/login issues one; review and publish verify it,
# so a caller cannot claim another user's identity or role.
# ---------------------------------------------------------------------------

TOKEN_TTL_SECONDS = 8 * 3600


def _secret() -> bytes:
    if settings.auth_secret:
        return settings.auth_secret.encode()
    # Deterministic fallback so several workers agree; set AUTH_SECRET in production.
    return hashlib.sha256(("lineage-auth:" + settings.lineage_users_json).encode()).digest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def issue_token(username: str, now: float | None = None) -> str:
    body = _b64(json.dumps({"u": username, "exp": int((now or time.time()) + TOKEN_TTL_SECONDS)}).encode())
    sig = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_token(token: str | None, now: float | None = None) -> AuthenticatedUser | None:
    """Return the user a valid, unexpired token belongs to; the role is re-read from config."""
    if not token or token.count(".") != 1:
        return None
    body, sig = token.split(".")
    expected = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        username, exp = str(claims["u"]), int(claims["exp"])
    except (ValueError, KeyError, TypeError):
        return None
    if exp < (now or time.time()):
        return None
    role = role_for_user(username)
    return AuthenticatedUser(username=username, role=role) if role else None
