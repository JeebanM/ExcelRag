"""Authentication providers for Google Drive (OAuth 2.0, Service Account, Local)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import threading
import time
from typing import Any, Callable, Protocol, Sequence

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow

from app.config import Settings, get_settings
from app.config.google_oauth import (
    ALLOWED_RETURNED_GOOGLE_SCOPES,
    DRIVE_SCOPES,
    DRIVE_WRITE_SCOPES,
    GOOGLE_SCOPES,
    REQUIRED_GOOGLE_SCOPES,
    build_google_oauth_config,
    has_drive_write_scope,
    has_required_google_scopes,
    normalize_scopes,
)

logger = logging.getLogger(__name__)

OAUTH_STATE_TTL_SECONDS = 600
MAX_PENDING_OAUTH_STATES = 100

_TOKEN_LOCKS_GUARD = threading.Lock()
_TOKEN_LOCKS: dict[Path, threading.RLock] = {}


def _get_token_lock(token_path: Path) -> threading.RLock:
    """Return a re-entrant lock scoped to a specific token file path."""
    resolved = token_path.resolve()
    with _TOKEN_LOCKS_GUARD:
        lock = _TOKEN_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _TOKEN_LOCKS[resolved] = lock
        return lock


class DriveConfigurationError(RuntimeError):
    """Raised when Google Drive credentials, OAuth setup, or folder ID are invalid."""


class DriveTokenExpiredError(DriveConfigurationError):
    """Raised when an OAuth access token is expired and cannot be refreshed cleanly."""


class DriveAuthorizationRevokedError(DriveConfigurationError):
    """Raised when Google OAuth authorization/refresh token has been revoked."""


class DriveScopeMismatchError(DriveConfigurationError):
    """Raised when stored OAuth token scopes do not match required Drive permissions."""


class OAuthStateError(ValueError):
    """Raised when OAuth state validation fails (missing, expired, or mismatched)."""


class OAuthFlowError(RuntimeError):
    """Raised when Google OAuth authorization code exchange fails."""


@dataclass(frozen=True)
class PendingOAuthState:
    """Short-lived server-side state for CSRF and PKCE verification."""

    code_verifier: str | None
    created_at: float


class OAuthStateStore:
    """Thread-safe, single-use TTL store for OAuth CSRF state tokens."""

    def __init__(
        self,
        ttl_seconds: int = OAUTH_STATE_TTL_SECONDS,
        max_states: int = MAX_PENDING_OAUTH_STATES,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_states = max_states
        self._lock = threading.Lock()
        self._states: dict[str, PendingOAuthState] = {}

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._states.items()
            if (now - entry.created_at) > self._ttl_seconds
        ]
        for key in expired:
            del self._states[key]
        while len(self._states) >= self._max_states:
            oldest_key = min(self._states.items(), key=lambda item: item[1].created_at)[0]
            del self._states[oldest_key]

    def issue(self, code_verifier: str | None = None) -> str:
        """Create and store a new cryptographically random OAuth state value."""
        state = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            self._states[state] = PendingOAuthState(
                code_verifier=code_verifier,
                created_at=now,
            )
        return state

    def register(self, state: str, code_verifier: str | None = None) -> None:
        """Register a state token generated externally (e.g., by Flow)."""
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            self._states[state] = PendingOAuthState(
                code_verifier=code_verifier,
                created_at=now,
            )

    def consume(self, state: str | None) -> PendingOAuthState:
        """Validate and consume a state token once; raise OAuthStateError otherwise."""
        if not state or not state.strip():
            raise OAuthStateError("Missing OAuth state parameter.")
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            entry = self._states.pop(state.strip(), None)
        if entry is None:
            raise OAuthStateError(
                "Invalid or expired OAuth state parameter. Restart Google Drive login."
            )
        return entry

    def clear(self) -> None:
        """Clear all pending OAuth states (used in tests)."""
        with self._lock:
            self._states.clear()


_default_state_store = OAuthStateStore()


def get_oauth_state_store() -> OAuthStateStore:
    """Return the shared server-side OAuth state store."""
    return _default_state_store


def _apply_restrictive_permissions(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _backup_token_file(token_path: Path) -> Path | None:
    """Create a secure timestamped backup before replacing/invalidating an existing token."""
    if not token_path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = token_path.with_name(f"{token_path.name}.bak.{stamp}")
    counter = 1
    while backup_path.exists():
        backup_path = token_path.with_name(f"{token_path.name}.bak.{stamp}.{counter}")
        counter += 1
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(token_path, backup_path)
    _apply_restrictive_permissions(backup_path)
    logger.info("Preserved backup of existing OAuth token at %s.", backup_path.name)
    return backup_path


def _write_token_securely(token_path: Path, token_json: str) -> None:
    """Persist OAuth credentials JSON atomically with restrictive permissions and no token logging."""
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = token_path.with_suffix(".tmp")
    tmp_path.write_text(token_json, encoding="utf-8")
    _apply_restrictive_permissions(tmp_path)
    os.replace(tmp_path, token_path)
    _apply_restrictive_permissions(token_path)


def _is_revocation_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "invalid_grant" in text
        or "revoked" in text
        or "token has been expired or revoked" in text
    )


def _validate_granted_scopes(granted: Sequence[str] | str | None) -> list[str]:
    """Ensure every required Drive scope is granted and no unexpected scope was injected."""
    normalized = normalize_scopes(granted)
    if not normalized:
        return list(GOOGLE_SCOPES)
    granted_set = set(normalized)
    missing = sorted(REQUIRED_GOOGLE_SCOPES - granted_set)
    if missing:
        raise OAuthFlowError(
            "Required Google Drive permission(s) were not granted: "
            f"{', '.join(missing)}. Please approve Google Drive access on the consent screen."
        )
    unexpected = sorted(granted_set - ALLOWED_RETURNED_GOOGLE_SCOPES)
    if unexpected:
        raise OAuthFlowError(
            "Google OAuth returned unexpected scope(s) outside the configured policy: "
            f"{', '.join(unexpected)}."
        )
    return normalized


class DriveAuthProvider(Protocol):
    """Authentication provider abstraction for Google Drive access."""

    mode: str

    def has_client_secrets(self) -> bool: ...

    def has_write_scope(self) -> bool: ...

    def load_credentials(self) -> Any: ...


class OAuthDriveAuthProvider:
    """OAuth 2.0 Authorization Code Flow provider for Google Drive access."""

    mode = "oauth"

    def __init__(
        self,
        settings: Settings,
        *,
        state_store: OAuthStateStore | None = None,
        flow_factory: Callable[..., Flow] | None = None,
    ) -> None:
        self.settings = settings
        self.state_store = state_store or get_oauth_state_store()
        self._flow_factory = flow_factory or Flow.from_client_secrets_file

    def _oauth_config(self):
        return build_google_oauth_config(self.settings)

    def _client_secrets_path(self) -> Path | None:
        return self.settings.resolve_credential_path(
            self.settings.google_oauth_client_secrets_file
        )

    def _token_path(self, *, for_write: bool = False) -> Path | None:
        return self.settings.resolve_credential_path(
            self.settings.google_oauth_token_file,
            for_write=for_write,
        )

    def has_client_secrets(self) -> bool:
        path = self._client_secrets_path()
        return path is not None and path.exists()

    def build_authorization_url(self) -> tuple[str, str]:
        """Generate Google OAuth consent URL and store CSRF/PKCE state server-side."""
        try:
            oauth_cfg = self._oauth_config()
        except ValueError as exc:
            raise DriveConfigurationError(str(exc)) from exc

        secrets_path = oauth_cfg.client_secrets_path
        if secrets_path is None or not secrets_path.exists():
            raise DriveConfigurationError(
                "Google OAuth client secrets file is missing. "
                "Save your OAuth Web Client JSON to backend/credentials/oauth-client.json "
                "or set GOOGLE_OAUTH_CLIENT_SECRETS_FILE."
            )

        state = self.state_store.issue()
        flow = self._flow_factory(
            str(secrets_path),
            scopes=list(oauth_cfg.scopes),
            redirect_uri=oauth_cfg.redirect_uri,
        )
        # Do NOT pass include_granted_scopes="true": requesting incremental grants merges
        # legacy `drive.readonly` scopes and causes oauthlib scope-mismatch failures.
        auth_url, returned_state = flow.authorization_url(
            access_type="offline",
            prompt="consent",
            state=state,
        )
        effective_state = returned_state or state
        code_verifier = getattr(flow, "code_verifier", None)
        if effective_state != state:
            self.state_store.consume(state)
        self.state_store.register(effective_state, code_verifier=code_verifier)
        logger.info("Initiated Google Drive OAuth authorization flow.")
        return auth_url, effective_state

    def exchange_code(self, *, code: str, state: str) -> None:
        """Validate CSRF state, exchange auth code for tokens, validate scopes, and store securely."""
        pending = self.state_store.consume(state)

        try:
            oauth_cfg = self._oauth_config()
        except ValueError as exc:
            raise DriveConfigurationError(str(exc)) from exc

        secrets_path = oauth_cfg.client_secrets_path
        if secrets_path is None or not secrets_path.exists():
            raise DriveConfigurationError(
                "Google OAuth client secrets file is missing on backend."
            )

        token_path = oauth_cfg.token_write_path
        if token_path is None:
            raise DriveConfigurationError("GOOGLE_OAUTH_TOKEN_FILE is not configured.")

        try:
            flow_kwargs: dict[str, Any] = {
                "scopes": list(oauth_cfg.scopes),
                "state": state,
                "redirect_uri": oauth_cfg.redirect_uri,
            }
            if pending.code_verifier is not None:
                flow_kwargs["code_verifier"] = pending.code_verifier

            flow = self._flow_factory(str(secrets_path), **flow_kwargs)
            try:
                flow.fetch_token(code=code)
            except Warning as scope_warn:
                # oauthlib raises Warning when Google returns additional previously granted
                # scopes (e.g. legacy `drive.readonly` alongside `drive`). Validate strictly
                # that every required canonical scope was granted and no unknown scope appeared.
                new_scope = getattr(scope_warn, "new_scope", None)
                token_payload = getattr(scope_warn, "token", None)
                if new_scope is None or not isinstance(token_payload, dict):
                    raise
                validated = _validate_granted_scopes(new_scope)
                logger.warning(
                    "Google OAuth returned expanded granted scopes (%s); canonical required scopes verified.",
                    ", ".join(validated),
                )
                session = getattr(flow, "oauth2session", None)
                if session is None:
                    raise
                session.token = token_payload
                client_obj = getattr(session, "_client", None)
                if client_obj is not None:
                    client_obj.token = token_payload

            creds = flow.credentials
        except OAuthFlowError:
            raise
        except Exception as exc:
            logger.warning("Google OAuth token exchange failed: %s", exc.__class__.__name__)
            raise OAuthFlowError(f"Failed to exchange OAuth authorization code: {exc}") from exc

        if creds is None or not creds.valid:
            raise OAuthFlowError("Google OAuth returned invalid credentials.")

        _validate_granted_scopes(
            getattr(creds, "granted_scopes", None) or getattr(creds, "scopes", None)
        )

        # Canonicalize stored scopes to the verified required scopes when compatible,
        # ensuring persisted token JSON remains clean across future refreshes.
        if getattr(creds, "scopes", None) != list(oauth_cfg.scopes):
            try:
                creds._scopes = list(oauth_cfg.scopes)
            except Exception:
                pass

        with _get_token_lock(token_path):
            existing_read_path = self._token_path(for_write=False)
            if existing_read_path is not None and existing_read_path.exists():
                existing_scopes = self._read_stored_token_scopes()
                if existing_scopes is not None and not has_required_google_scopes(
                    existing_scopes
                ):
                    _backup_token_file(existing_read_path)
            _write_token_securely(token_path, creds.to_json())
        logger.info("Stored Google Drive OAuth token securely on backend.")

    def _read_stored_token_payload(self) -> dict[str, Any] | None:
        token_path = self._token_path(for_write=False)
        if token_path is None or not token_path.exists():
            return None
        try:
            raw = json.loads(token_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except Exception:
            return None

    def _read_stored_token_scopes(self) -> list[str] | None:
        raw = self._read_stored_token_payload()
        if raw is None:
            return None
        scopes = raw.get("scopes")
        if isinstance(scopes, list):
            return normalize_scopes(scopes)
        scope_str = raw.get("scope")
        if isinstance(scope_str, str):
            return normalize_scopes(scope_str)
        return None

    def get_granted_scopes(self) -> list[str]:
        """Return normalized scopes stored in the current OAuth token file (empty if absent)."""
        return self._read_stored_token_scopes() or []

    def has_compatible_scopes(self) -> bool:
        """Return True if the stored OAuth token satisfies all canonical required scopes."""
        scopes = self._read_stored_token_scopes()
        if scopes is None:
            return False
        return has_required_google_scopes(scopes)

    def has_write_scope(self) -> bool:
        scopes = self._read_stored_token_scopes()
        if scopes is None:
            return False
        return has_drive_write_scope(scopes)

    def backup_and_invalidate_incompatible_token(self) -> Path | None:
        """Back up and remove an outdated/incompatible token so reauthorization starts clean."""
        token_path = self._token_path(for_write=False)
        if token_path is None or not token_path.exists():
            return None
        scopes = self._read_stored_token_scopes()
        if scopes is not None and has_required_google_scopes(scopes):
            return None
        with _get_token_lock(token_path):
            backup = _backup_token_file(token_path)
            if token_path.exists():
                token_path.unlink()
            return backup

    def load_credentials(self, *, require_canonical_scopes: bool = False) -> Credentials:
        """Load stored OAuth credentials and refresh automatically if expired."""
        token_path = self._token_path(for_write=False)
        if token_path is None or not token_path.exists():
            raise DriveConfigurationError(
                "Google Drive is not connected via OAuth yet. Click 'Connect Google Drive' to authorize."
            )

        with _get_token_lock(token_path):
            stored_scopes = self._read_stored_token_scopes()
            if require_canonical_scopes and (
                stored_scopes is None or not has_required_google_scopes(stored_scopes)
            ):
                _backup_token_file(token_path)
                raise DriveScopeMismatchError(
                    "Stored Google Drive OAuth token has outdated or incompatible scopes. "
                    "Click 'Reconnect Google Drive' to grant https://www.googleapis.com/auth/drive."
                )

            effective_scopes = stored_scopes if stored_scopes else list(GOOGLE_SCOPES)

            try:
                creds = Credentials.from_authorized_user_file(
                    str(token_path), effective_scopes
                )
            except Exception as exc:
                raise DriveConfigurationError(
                    f"Stored OAuth token file could not be read: {exc}"
                ) from exc

            if creds.expired:
                if not creds.refresh_token:
                    raise DriveTokenExpiredError(
                        "Google OAuth access token expired and no refresh token is available. "
                        "Click 'Reconnect Google Drive' to reauthorize."
                    )
                try:
                    creds.refresh(Request())
                except RefreshError as exc:
                    if _is_revocation_error(exc):
                        _backup_token_file(token_path)
                        raise DriveAuthorizationRevokedError(
                            "Google Drive authorization was revoked or refresh token expired. "
                            "Click 'Reconnect Google Drive' to reauthorize."
                        ) from exc
                    raise DriveTokenExpiredError(
                        f"Failed to refresh expired Google OAuth token: {exc}. Reconnect Google Drive."
                    ) from exc
                except Exception as exc:
                    if _is_revocation_error(exc):
                        _backup_token_file(token_path)
                        raise DriveAuthorizationRevokedError(
                            "Google Drive authorization was revoked. "
                            "Click 'Reconnect Google Drive' to reauthorize."
                        ) from exc
                    raise DriveTokenExpiredError(
                        f"Failed to refresh Google OAuth token: {exc}. Reconnect Google Drive."
                    ) from exc

                write_path = self._token_path(for_write=True) or token_path
                _write_token_securely(write_path, creds.to_json())
                logger.info("Refreshed expired Google Drive OAuth access token.")

            if not creds.valid:
                raise DriveConfigurationError(
                    "Google OAuth credentials are invalid. Reconnect Google Drive."
                )
            return creds

    def disconnect(self, *, backup_before_remove: bool = False) -> bool:
        """Delete stored OAuth token file from backend if present."""
        removed = False
        for path in {
            self._token_path(for_write=False),
            self._token_path(for_write=True),
        }:
            if path is not None and path.exists():
                with _get_token_lock(path):
                    if backup_before_remove:
                        _backup_token_file(path)
                    if path.exists():
                        path.unlink()
                        removed = True
        return removed


class ServiceAccountDriveAuthProvider:
    """Optional Google Service Account authentication provider."""

    mode = "service_account"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _sa_path(self) -> Path | None:
        return self.settings.resolve_credential_path(
            self.settings.google_service_account_file
        )

    def has_client_secrets(self) -> bool:
        path = self._sa_path()
        return path is not None and path.exists()

    def has_write_scope(self) -> bool:
        return self.has_client_secrets()

    def has_compatible_scopes(self) -> bool:
        return self.has_client_secrets()

    def get_granted_scopes(self) -> list[str]:
        return list(GOOGLE_SCOPES) if self.has_client_secrets() else []

    def load_credentials(self) -> Any:
        cred_path = self._sa_path()
        if cred_path is None or not cred_path.exists():
            raise DriveConfigurationError(
                "Google service account JSON file is not configured or missing on disk."
            )
        return service_account.Credentials.from_service_account_file(
            str(cred_path),
            scopes=list(GOOGLE_SCOPES),
        )


class LocalDriveAuthProvider:
    """Offline local-folder mode provider (cloud Drive sync disabled)."""

    mode = "local"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def has_client_secrets(self) -> bool:
        return False

    def has_write_scope(self) -> bool:
        return False

    def has_compatible_scopes(self) -> bool:
        return False

    def get_granted_scopes(self) -> list[str]:
        return []

    def load_credentials(self) -> Any:
        raise DriveConfigurationError(
            "Cloud Google Drive sync is disabled when GOOGLE_AUTH_MODE=local. "
            "Use local ingestion or set GOOGLE_AUTH_MODE=oauth."
        )


def build_auth_provider(settings: Settings | None = None) -> DriveAuthProvider:
    """Instantiate the configured Drive authentication provider."""
    cfg = settings or get_settings()
    mode = cfg.google_auth_mode.strip().lower()
    if mode == "oauth":
        return OAuthDriveAuthProvider(cfg)
    if mode == "service_account":
        return ServiceAccountDriveAuthProvider(cfg)
    if mode == "local":
        return LocalDriveAuthProvider(cfg)
    raise DriveConfigurationError(
        f"Unsupported GOOGLE_AUTH_MODE '{cfg.google_auth_mode}'. "
        "Allowed modes: 'oauth', 'service_account', 'local'."
    )


__all__ = [
    "DRIVE_SCOPES",
    "DRIVE_WRITE_SCOPES",
    "DriveAuthProvider",
    "DriveAuthorizationRevokedError",
    "DriveConfigurationError",
    "DriveScopeMismatchError",
    "DriveTokenExpiredError",
    "GOOGLE_SCOPES",
    "LocalDriveAuthProvider",
    "OAuthDriveAuthProvider",
    "OAuthFlowError",
    "OAuthStateError",
    "OAuthStateStore",
    "PendingOAuthState",
    "REQUIRED_GOOGLE_SCOPES",
    "ServiceAccountDriveAuthProvider",
    "build_auth_provider",
    "get_oauth_state_store",
    "has_drive_write_scope",
]
