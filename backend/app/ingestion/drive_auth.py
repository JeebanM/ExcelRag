"""Authentication providers for Google Drive (OAuth 2.0, Service Account, Local)."""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
DRIVE_WRITE_SCOPES = {
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/drive.file",
}
OAUTH_STATE_TTL_SECONDS = 600


def has_drive_write_scope(scopes: Sequence[str] | None) -> bool:
    """Return True if granted scopes allow creating folders and uploading files to Drive."""
    if not scopes:
        return False
    return any(s in DRIVE_WRITE_SCOPES for s in scopes)


class DriveConfigurationError(RuntimeError):
    """Raised when Google Drive credentials, OAuth setup, or folder ID are invalid."""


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

    def __init__(self, ttl_seconds: int = OAUTH_STATE_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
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


def _write_token_securely(token_path: Path, token_json: str) -> None:
    """Persist OAuth credentials JSON with restrictive permissions and no token logging."""
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = token_path.with_suffix(".tmp")
    tmp_path.write_text(token_json, encoding="utf-8")
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, token_path)
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        pass


class DriveAuthProvider(Protocol):
    """Authentication provider abstraction for Google Drive access."""

    mode: str

    def has_client_secrets(self) -> bool: ...

    def has_write_scope(self) -> bool: ...

    def load_credentials(self) -> Any: ...


class OAuthDriveAuthProvider:
    """OAuth 2.0 Authorization Code Flow provider for personal Google Drive access."""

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
        secrets_path = self._client_secrets_path()
        if secrets_path is None or not secrets_path.exists():
            raise DriveConfigurationError(
                "Google OAuth client secrets file is missing. "
                "Save your OAuth Web Client JSON to backend/credentials/oauth-client.json "
                "or set GOOGLE_OAUTH_CLIENT_SECRETS_FILE."
            )

        state = self.state_store.issue()
        flow = self._flow_factory(
            str(secrets_path),
            scopes=DRIVE_SCOPES,
            redirect_uri=self.settings.google_oauth_redirect_uri,
        )
        auth_url, returned_state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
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
        """Validate CSRF state, exchange auth code for tokens, and store securely."""
        pending = self.state_store.consume(state)

        secrets_path = self._client_secrets_path()
        if secrets_path is None or not secrets_path.exists():
            raise DriveConfigurationError(
                "Google OAuth client secrets file is missing on backend."
            )

        token_path = self._token_path(for_write=True)
        if token_path is None:
            raise DriveConfigurationError("GOOGLE_OAUTH_TOKEN_FILE is not configured.")

        try:
            flow_kwargs: dict[str, Any] = {
                "scopes": DRIVE_SCOPES,
                "state": state,
                "redirect_uri": self.settings.google_oauth_redirect_uri,
            }
            if pending.code_verifier is not None:
                flow_kwargs["code_verifier"] = pending.code_verifier

            flow = self._flow_factory(str(secrets_path), **flow_kwargs)
            flow.fetch_token(code=code)
            creds = flow.credentials
        except Exception as exc:
            logger.warning("Google OAuth token exchange failed: %s", exc.__class__.__name__)
            raise OAuthFlowError(f"Failed to exchange OAuth authorization code: {exc}") from exc

        if creds is None or not creds.valid:
            raise OAuthFlowError("Google OAuth returned invalid credentials.")

        _write_token_securely(token_path, creds.to_json())
        logger.info("Stored Google Drive OAuth token securely on backend.")

    def _read_stored_token_scopes(self) -> list[str] | None:
        token_path = self._token_path(for_write=False)
        if token_path is None or not token_path.exists():
            return None
        try:
            raw = json.loads(token_path.read_text(encoding="utf-8"))
            scopes = raw.get("scopes")
            return [str(s) for s in scopes] if isinstance(scopes, list) else None
        except Exception:
            return None

    def has_write_scope(self) -> bool:
        scopes = self._read_stored_token_scopes()
        if scopes is None:
            return False
        return has_drive_write_scope(scopes)

    def load_credentials(self) -> Credentials:
        """Load stored OAuth credentials and refresh automatically if expired."""
        token_path = self._token_path(for_write=False)
        if token_path is None or not token_path.exists():
            raise DriveConfigurationError(
                "Google Drive is not connected via OAuth yet. Click 'Connect Google Drive' to authorize."
            )

        stored_scopes = self._read_stored_token_scopes()
        effective_scopes = stored_scopes if stored_scopes else DRIVE_SCOPES

        try:
            creds = Credentials.from_authorized_user_file(str(token_path), effective_scopes)
        except Exception as exc:
            raise DriveConfigurationError(
                f"Stored OAuth token file could not be read: {exc}"
            ) from exc

        if creds.expired:
            if not creds.refresh_token:
                raise DriveConfigurationError(
                    "Google OAuth access token expired and no refresh token is available. "
                    "Reconnect Google Drive."
                )
            try:
                creds.refresh(Request())
            except Exception as exc:
                raise DriveConfigurationError(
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

    def disconnect(self) -> bool:
        """Delete stored OAuth token file from backend if present."""
        removed = False
        for path in {
            self._token_path(for_write=False),
            self._token_path(for_write=True),
        }:
            if path is not None and path.exists():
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

    def load_credentials(self) -> Any:
        cred_path = self._sa_path()
        if cred_path is None or not cred_path.exists():
            raise DriveConfigurationError(
                "Google service account JSON file is not configured or missing on disk."
            )
        return service_account.Credentials.from_service_account_file(
            str(cred_path),
            scopes=DRIVE_SCOPES,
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
