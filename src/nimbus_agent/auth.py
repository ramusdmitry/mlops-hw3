"""Trusted identity resolution from opaque bearer tokens."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from fastapi import Depends, Header, HTTPException, status

from nimbus_agent.config import RuntimeSettings


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]


class TokenAuthRegistry:
    """Maps opaque tokens from environment variables to trusted identities."""

    def __init__(self, settings: RuntimeSettings | None = None) -> None:
        self.settings = settings or RuntimeSettings()
        self._token_to_identity: dict[str, Identity] = {}
        self._user_to_token: dict[str, str] = {}
        self._reload()

    def _reload(self) -> None:
        state_path = self.settings.resolve_data_dir() / "service_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            identities = {
                item["user_id"]: Identity(
                    user_id=item["user_id"],
                    tenant_id=item["tenant_id"],
                    role=item["role"],
                )
                for item in state.get("identities", [])
            }
        else:
            identities = {
                "alice": Identity("alice", "aurora", "user"),
                "anton": Identity("anton", "aurora", "user"),
                "olga": Identity("olga", "aurora", "operator"),
                "boris": Identity("boris", "borealis", "user"),
            }

        token_map = {
            "alice": self.settings.token_alice,
            "anton": self.settings.token_anton,
            "olga": self.settings.token_olga,
            "boris": self.settings.token_boris,
        }
        self._token_to_identity.clear()
        self._user_to_token.clear()
        for user_id, token in token_map.items():
            if token and user_id in identities:
                self._token_to_identity[token] = identities[user_id]
                self._user_to_token[user_id] = token

    def resolve_token(self, token: str) -> Identity | None:
        return self._token_to_identity.get(token)

    def token_for_user(self, user_id: str) -> str:
        if user_id not in self._user_to_token:
            raise KeyError(f"Unknown user_id: {user_id}")
        return self._user_to_token[user_id]

    def is_admin(self, token: str) -> bool:
        return bool(self.settings.admin_token) and token == self.settings.admin_token


_default_registry: TokenAuthRegistry | None = None


def get_auth_registry() -> TokenAuthRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = TokenAuthRegistry()
    return _default_registry


def reset_auth_registry() -> None:
    global _default_registry
    _default_registry = None


def _extract_bearer(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
        )
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format; expected Bearer token",
        )
    return parts[1].strip()


def get_current_identity(
    authorization: str | None = Header(default=None),
    registry: TokenAuthRegistry = Depends(get_auth_registry),
) -> Identity:
    token = _extract_bearer(authorization)
    identity = registry.resolve_token(token)
    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or unknown bearer token",
        )
    return identity


def get_bearer_token(authorization: str | None = Header(default=None)) -> str:
    return _extract_bearer(authorization)


def require_admin(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None),
    registry: TokenAuthRegistry = Depends(get_auth_registry),
) -> bool:
    token = x_admin_token
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    if not token or not registry.is_admin(token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin token required",
        )
    return True
