"""Request authentication and conversation tokens for the web service.

- The site's server-side route proves itself with a shared Bearer key (browsers never see it).
- A conversation token is `<random>.<signature>`: the random part IS the session id; the signature is an HMAC of it with
  a server-only secret. Clients can't choose a session id (no fixation, no guessing another's) and can't forge one.
"""

import base64
import hashlib
import hmac
import secrets

MIN_SECRET_CHARS = 32


def key_matches(provided: str | None, expected: str) -> bool:
    """Constant-time comparison. An unset expected key never matches (fail closed)."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode(), expected.encode())


def bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


class SessionTokens:
    def __init__(self, secret: str) -> None:
        if len(secret) < MIN_SECRET_CHARS:
            raise ValueError(f"session secret must be at least {MIN_SECRET_CHARS} characters")
        self._secret = secret.encode()

    def _sign(self, session_id: str) -> str:
        mac = hmac.new(self._secret, b"session:" + session_id.encode(), hashlib.sha256).digest()[:16]
        return base64.urlsafe_b64encode(mac).decode().rstrip("=")

    def mint(self) -> tuple[str, str]:
        """Returns (token for the client, session id for the service)."""
        session_id = secrets.token_urlsafe(18)  # 24 chars, 144 bits
        return f"{session_id}.{self._sign(session_id)}", session_id

    def verify(self, token: str | None) -> str | None:
        """The session id if the token was minted by us and is untampered, else None."""
        if not token or len(token) > 128:
            return None
        session_id, dot, signature = token.partition(".")
        if not dot or not session_id or not hmac.compare_digest(signature.encode(), self._sign(session_id).encode()):
            return None
        return session_id
