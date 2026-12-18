from __future__ import annotations

import hmac
import json
from uuid import UUID

from sqlalchemy.orm import Session

from rag.config import Settings
from rag.domain.errors import UnauthorizedError
from rag.domain.models import AuthContext
from rag.storage import repositories as repo


def resolve_auth(token: str | None, settings: Settings, session: Session) -> AuthContext:
    if not token:
        raise UnauthorizedError("Missing bearer token")
    if settings.auth_mode == "demo":
        if not hmac.compare_digest(token, settings.demo_token):
            raise UnauthorizedError("Invalid bearer token")
        tenant_id = settings.demo_tenant_id
        repo.upsert_tenant(session, tenant_id, "demo")
        principal = repo.get_or_create_principal(
            session, tenant_id, settings.demo_principal_subject, settings.demo_principal_role
        )
        session.commit()
        return AuthContext(
            tenant_id=tenant_id,
            principal_id=principal.id,
            subject=principal.subject,
            role=principal.role,
        )

    try:
        token_map = json.loads(settings.token_map_json or "{}")
    except json.JSONDecodeError:
        raise UnauthorizedError("Invalid token configuration") from None
    entry = token_map.get(token)
    if not isinstance(entry, dict):
        raise UnauthorizedError("Invalid bearer token")
    try:
        tenant_id = UUID(str(entry["tenant_id"]))
        subject = str(entry["subject"])
        role = str(entry.get("role", "member"))
    except (KeyError, ValueError):
        raise UnauthorizedError("Invalid token configuration") from None
    repo.upsert_tenant(session, tenant_id, subject)
    principal = repo.get_or_create_principal(session, tenant_id, subject, role)
    session.commit()
    return AuthContext(tenant_id=tenant_id, principal_id=principal.id, subject=principal.subject, role=principal.role)
