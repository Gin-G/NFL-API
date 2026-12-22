"""One gate for every request that changes something.

Any method other than GET, HEAD or OPTIONS needs the admin token in the
X-API-Token header. It is middleware rather than a dependency on each route so
that a new write endpoint is protected without anyone remembering to do it.
Reads stay public: NickKnows, Sharp Edge, DeFS and WhoYaGot use them.
"""
import hmac
import json
import os
from urllib.parse import unquote

TOKEN_FILE = os.getenv("ADMIN_TOKEN_FILE", "/var/run/secrets/admin/token")
HEADER = b"x-api-token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
# Checks its own X-Experiment-Token (api/experiments.py).
OWN_AUTH = {"/experiments/run"}


def expected_token() -> str:
    """Read per request, so a rotation in OpenBao applies without a restart."""
    try:
        with open(TOKEN_FILE) as f:
            token = f.read().strip()
        if token:
            return token
    except OSError:
        pass
    return os.getenv("ADMIN_TOKEN", "").strip()


class RequireTokenForWrites:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] in SAFE_METHODS
                or unquote(scope["path"]).rstrip("/") in OWN_AUTH):
            return await self.app(scope, receive, send)
        expected = expected_token()
        sent = dict(scope.get("headers", [])).get(HEADER, b"")
        if not expected:
            # Fail closed: a missing secret must not reopen the API.
            return await _refuse(send, 503, "Writes are off: no admin token is configured.")
        if not hmac.compare_digest(sent, expected.encode()):
            return await _refuse(send, 401, "Wrong or missing X-API-Token.")
        return await self.app(scope, receive, send)


async def _refuse(send, status, detail):
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
