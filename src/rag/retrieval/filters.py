from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, Range

from rag.security.grants import VersionRef


def _date_to_ts(value: date | datetime | str | None, *, end_of_day: bool = False) -> int | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=UTC)
        return int(dt.timestamp())
    if isinstance(value, date):
        return int(datetime(value.year, value.month, value.day, 23 if end_of_day else 0, 59 if end_of_day else 0, 59 if end_of_day else 0, tzinfo=UTC).timestamp())
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    if end_of_day and dt.hour == 0 and dt.minute == 0 and dt.second == 0:
        dt = dt.replace(hour=23, minute=59, second=59)
    return int(dt.timestamp())


def build_qdrant_filter(
    tenant_id: UUID,
    version_ids: list[UUID],
    *,
    document_ids: list[UUID] | None = None,
    date_from: date | datetime | str | None = None,
    date_to: date | datetime | str | None = None,
) -> Filter:
    if not version_ids:
        raise ValueError("build_qdrant_filter requires at least one authorized version id")
    must: list[Any] = [
        FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
        FieldCondition(key="version_id", match=MatchAny(any=[str(v) for v in version_ids])),
    ]
    if document_ids:
        must.append(FieldCondition(key="document_id", match=MatchAny(any=[str(d) for d in document_ids])))
    ts_from = _date_to_ts(date_from)
    ts_to = _date_to_ts(date_to, end_of_day=True)
    if ts_from is not None or ts_to is not None:
        must.append(FieldCondition(key="publication_ts", range=Range(gte=ts_from, lte=ts_to)))
    return Filter(must=must)


def filter_snapshot_refs(
    refs: list[VersionRef],
    *,
    document_ids: list[UUID] | None = None,
    date_from: date | datetime | str | None = None,
    date_to: date | datetime | str | None = None,
    section: str | None = None,
) -> list[VersionRef]:
    out = list(refs)
    if document_ids:
        allowed = set(document_ids)
        out = [ref for ref in out if ref.document_id in allowed]
    ts_from = _date_to_ts(date_from)
    ts_to = _date_to_ts(date_to, end_of_day=True)
    if ts_from is not None or ts_to is not None:
        filtered = []
        for ref in out:
            raw = (ref.doc_metadata or {}).get("publication_date")
            ts = _date_to_ts(raw) if raw else None
            if ts is None:
                continue
            if ts_from is not None and ts < ts_from:
                continue
            if ts_to is not None and ts > ts_to:
                continue
            filtered.append(ref)
        out = filtered
    return out
