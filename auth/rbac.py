"""
auth/rbac.py - Role-based access control FastAPI dependencies.
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import Depends, HTTPException, status

from auth.jwt_handler import get_current_token

logger = logging.getLogger(__name__)


def require_role(*allowed_roles: str):
    """
    FastAPI dependency factory. Returns a dependency that enforces role access.

    Usage:
        @app.get("/endpoint", dependencies=[Depends(require_role("admin", "system"))])

    Args:
        *allowed_roles: One or more roles that are permitted to access the endpoint.
    """
    def _check(payload: dict = Depends(get_current_token)) -> dict:
        role = payload.get("role", "")
        if role not in allowed_roles:
            logger.warning("Access denied | role=%s | required=%s | subject=%s",
                           role, allowed_roles, payload.get("sub"))
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{role}' is not permitted. Required: {list(allowed_roles)}",
            )
        logger.debug("Access granted | role=%s | subject=%s", role, payload.get("sub"))
        return payload
    return _check


def require_org_access(member_org_id: str):
    """
    FastAPI dependency factory. Ensures the caller's org_id matches the resource org.
    Admins and system roles bypass this check.
    """
    def _check(payload: dict = Depends(get_current_token)) -> dict:
        role = payload.get("role", "")
        caller_org = payload.get("org_id", "")
        if role in ("admin", "system"):
            return payload  # org-level bypass for admin/system
        if caller_org != member_org_id:
            logger.warning("Org access denied | caller_org=%s | resource_org=%s",
                           caller_org, member_org_id)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied — org mismatch",
            )
        return payload
    return _check
