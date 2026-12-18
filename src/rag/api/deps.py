from __future__ import annotations

from collections.abc import Iterator

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from rag.domain.models import AuthContext
from rag.runtime import Runtime
from rag.security.auth import resolve_auth

security = HTTPBearer(auto_error=False)


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_session(request: Request) -> Iterator[Session]:
    session: Session = request.app.state.runtime.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    session: Session = Depends(get_session),
) -> AuthContext:
    token = credentials.credentials if credentials is not None else None
    auth = resolve_auth(token, request.app.state.runtime.settings, session)
    return auth.model_copy(update={"request_id": getattr(request.state, "request_id", None)})
