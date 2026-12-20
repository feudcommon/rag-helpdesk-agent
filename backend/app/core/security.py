"""Admin authentication via a shared API key header (`X-API-Key`).

Chat is open; anything that changes the knowledge base (upload, delete, re-index)
requires the key. Uses a constant-time comparison to avoid timing attacks.
"""

import secrets
from typing import Annotated

from fastapi import Depends, Header

from app.core.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError


def require_admin(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    if x_api_key is None or not secrets.compare_digest(x_api_key, settings.admin_api_key):
        raise UnauthorizedError("Missing or invalid API key.")
