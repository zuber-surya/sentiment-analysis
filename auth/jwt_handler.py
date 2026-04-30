"""
auth/jwt_handler.py - JWT token issuance and verification.
Uses HS256 (symmetric) for simplicity. Swap to RS256 for production.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt
from fastapi import HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import config

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)

# Valid roles per the VASL ALAP V1 spec
VALID_ROLES = {"therapist", "admin", "system", "research_readonly"}


def create_token(
    subject: str,
    role: str,
    org_id: str = "unknown",
    expiry_minutes: Optional[int] = None,
) -> str:
    """
    Issue a JWT token for the given subject and role.

    Args:
        subject:        User or service identifier (e.g. therapist ID)
        role:           One of: therapist | admin | system | research_readonly
        org_id:         Organisation the token is scoped to
        expiry_minutes: Token lifetime in minutes (defaults to config value)

    Returns:
        Signed JWT string
    """
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of: {VALID_ROLES}")

    expiry = expiry_minutes or config.JWT_EXPIRY_MINUTES
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "org_id": org_id,
        "iat": now,
        "exp": now + timedelta(minutes=expiry),
    }
    token = jwt.encode(payload, config.JWT_SECRET_KEY, algorithm=config.JWT_ALGORITHM)
    logger.debug("Token issued | subject=%s | role=%s | org_id=%s | expiry=%dm",
                 subject, role, org_id, expiry)
    return token


def decode_token(token: str) -> dict:
    """
    Decode and verify a JWT token.

    Returns:
        Decoded payload dict

    Raises:
        HTTPException 401 if token is invalid or expired
    """
    try:
        payload = jwt.decode(token, config.JWT_SECRET_KEY, algorithms=[config.JWT_ALGORITHM])
        return payload
    except JWTError as exc:
        logger.warning("JWT decode failed | error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_token(
    credentials: HTTPAuthorizationCredentials = Security(_bearer),
) -> dict:
    """
    FastAPI dependency — extracts and verifies the Bearer token.
    Returns the decoded payload.
    """
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_token(credentials.credentials)
