"""Centralized single source of truth for Google OAuth 2.0 scopes and configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

from app.config.settings import Settings

# Canonical Google OAuth 2.0 scopes requested by ExcelRAG.
#
# Why `https://www.googleapis.com/auth/drive` is the minimum scope that supports all
# required ExcelRAG functionality:
# 1. Synchronization & Discovery: List, read metadata, download, and watch changes
#    (files.list, files.get, files.get_media, changes.list, about.get) inside arbitrary
#    user-configured Drive folders (`drive.file` only sees files created by the app).
# 2. Local-to-Drive Migration: Create dedicated folders and upload/verify Excel files
#    into existing folders (`files.create`), which `drive.readonly` forbids.
# 3. Least-Privilege Discipline: `about().get(fields="user(displayName,emailAddress)")`
#    provides the connected account identity under the Drive scope without requesting
#    extra `openid` / `userinfo.*` permissions.
GOOGLE_SCOPES: tuple[str, ...] = ("https://www.googleapis.com/auth/drive",)

# Backward-compatible mutable list alias expected by existing modules/tests.
DRIVE_SCOPES: list[str] = list(GOOGLE_SCOPES)

# Scopes that MUST be present in any granted OAuth token for full ExcelRAG operation.
REQUIRED_GOOGLE_SCOPES: frozenset[str] = frozenset(GOOGLE_SCOPES)

# Legacy scope previously granted to earlier ExcelRAG tokens; Google may still return it
# alongside `drive` when re-consenting an existing grant.
LEGACY_READONLY_SCOPES: frozenset[str] = frozenset(
    {"https://www.googleapis.com/auth/drive.readonly"}
)

# Superset of scopes permitted in a callback response ONLY when all REQUIRED_GOOGLE_SCOPES
# are also present (prevents arbitrary scope expansion while tolerating Google's legacy merge).
ALLOWED_RETURNED_GOOGLE_SCOPES: frozenset[str] = frozenset(
    {*GOOGLE_SCOPES, *LEGACY_READONLY_SCOPES}
)

# Scopes that grant write/upload/folder-creation privileges in Google Drive.
DRIVE_WRITE_SCOPES: frozenset[str] = frozenset(
    {
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/drive.file",
    }
)


def normalize_scopes(raw_scopes: str | Iterable[str] | None) -> list[str]:
    """Normalize a space-delimited scope string or iterable into unique ordered scope strings."""
    if raw_scopes is None:
        return []
    if isinstance(raw_scopes, str):
        parts = raw_scopes.split()
    else:
        parts = [str(item).strip() for item in raw_scopes]
    seen: set[str] = set()
    ordered: list[str] = []
    for scope in parts:
        cleaned = scope.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def has_drive_write_scope(scopes: Iterable[str] | None) -> bool:
    """Return True if granted scopes allow creating folders and uploading files to Drive."""
    normalized = normalize_scopes(scopes)
    return any(scope in DRIVE_WRITE_SCOPES for scope in normalized)


def has_required_google_scopes(scopes: Iterable[str] | None) -> bool:
    """Return True when every canonical required scope is present."""
    normalized = set(normalize_scopes(scopes))
    return REQUIRED_GOOGLE_SCOPES.issubset(normalized)


def validate_oauth_redirect_uri(redirect_uri: str) -> str:
    """Validate that the configured OAuth redirect URI is safe and well-formed."""
    cleaned = (redirect_uri or "").strip()
    parsed = urlparse(cleaned)
    if not cleaned or parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            "GOOGLE_OAUTH_REDIRECT_URI must be a valid http:// or https:// URL."
        )
    if parsed.fragment or parsed.username or parsed.password:
        raise ValueError(
            "GOOGLE_OAUTH_REDIRECT_URI must not contain fragments or embedded credentials."
        )
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise ValueError(
            "Non-localhost GOOGLE_OAUTH_REDIRECT_URI must use https://."
        )
    return cleaned


def validate_frontend_redirect_base(frontend_url: str) -> str:
    """Validate FRONTEND_URL to prevent open redirects in OAuth callback responses."""
    cleaned = (frontend_url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if not cleaned or parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("FRONTEND_URL must be a valid http:// or https:// origin.")
    if parsed.fragment or parsed.username or parsed.password:
        raise ValueError("FRONTEND_URL must not contain fragments or credentials.")
    return cleaned


@dataclass(frozen=True)
class GoogleOAuthConfig:
    """Centralized, validated Google OAuth 2.0 configuration for backend endpoints."""

    scopes: tuple[str, ...]
    required_scopes: frozenset[str]
    allowed_returned_scopes: frozenset[str]
    redirect_uri: str
    frontend_url: str
    client_secrets_path: Path | None
    token_path: Path | None
    token_write_path: Path | None


def build_google_oauth_config(settings: Settings) -> GoogleOAuthConfig:
    """Build the single canonical GoogleOAuthConfig from application settings."""
    redirect_uri = validate_oauth_redirect_uri(settings.google_oauth_redirect_uri)
    frontend_url = validate_frontend_redirect_base(settings.frontend_url)
    return GoogleOAuthConfig(
        scopes=GOOGLE_SCOPES,
        required_scopes=REQUIRED_GOOGLE_SCOPES,
        allowed_returned_scopes=ALLOWED_RETURNED_GOOGLE_SCOPES,
        redirect_uri=redirect_uri,
        frontend_url=frontend_url,
        client_secrets_path=settings.resolve_credential_path(
            settings.google_oauth_client_secrets_file
        ),
        token_path=settings.resolve_credential_path(
            settings.google_oauth_token_file, for_write=False
        ),
        token_write_path=settings.resolve_credential_path(
            settings.google_oauth_token_file, for_write=True
        ),
    )


__all__ = [
    "ALLOWED_RETURNED_GOOGLE_SCOPES",
    "DRIVE_SCOPES",
    "DRIVE_WRITE_SCOPES",
    "GOOGLE_SCOPES",
    "GoogleOAuthConfig",
    "LEGACY_READONLY_SCOPES",
    "REQUIRED_GOOGLE_SCOPES",
    "build_google_oauth_config",
    "has_drive_write_scope",
    "has_required_google_scopes",
    "normalize_scopes",
    "validate_frontend_redirect_base",
    "validate_oauth_redirect_uri",
]
