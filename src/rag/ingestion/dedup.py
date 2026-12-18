from __future__ import annotations

import importlib.metadata
from urllib.parse import urlparse
from uuid import UUID

import numpy as np
import redis
from datasketch import MinHash, MinHashLSH

from rag.config import Settings, canonical_hash
from rag.domain.ids import sha256_text
from rag.ingestion.normalize import normalize_for_similarity, word_shingles

MINHASH_SIGNATURE_SCHEME = "affine32"


def _datasketch_version() -> str:
    try:
        return importlib.metadata.version("datasketch")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def minhash_scheme_fp(settings: Settings) -> str:
    return canonical_hash(
        {
            "schema": "minhash-v1",
            "num_perm": settings.minhash_num_perm,
            "shingle_size": settings.minhash_shingle_size,
            "seed": settings.minhash_seed,
            "normalizer": "nfkc-casefold-ws-v1",
            "scheme": MINHASH_SIGNATURE_SCHEME,
            "datasketch": _datasketch_version(),
        }
    )


def build_minhash(text: str, settings: Settings) -> tuple[MinHash, int, str]:
    shingles = word_shingles(text, settings.minhash_shingle_size)
    normalized_hash = sha256_text(normalize_for_similarity(text))
    mh = MinHash(num_perm=settings.minhash_num_perm, seed=settings.minhash_seed, scheme=MINHASH_SIGNATURE_SCHEME)
    if shingles:
        mh.update_batch([s.encode("utf-8") for s in shingles])
    return mh, len(shingles), normalized_hash


def serialize_minhash(mh: MinHash) -> bytes:
    return np.asarray(mh.hashvalues, dtype="<u4").tobytes()


def deserialize_minhash(raw: bytes, settings: Settings) -> MinHash:
    values = np.frombuffer(raw, dtype="<u4").copy()
    if len(values) != settings.minhash_num_perm:
        raise ValueError(f"Signature length {len(values)} does not match num_perm {settings.minhash_num_perm}")
    return MinHash(
        num_perm=settings.minhash_num_perm,
        seed=settings.minhash_seed,
        scheme=MINHASH_SIGNATURE_SCHEME,
        hashvalues=values,
    )


def _redis_params(url: str) -> dict:
    parsed = urlparse(url)
    params: dict = {"host": parsed.hostname or "localhost", "port": parsed.port or 6379}
    db = (parsed.path or "/0").lstrip("/")
    params["db"] = int(db or 0)
    if parsed.password:
        params["password"] = parsed.password
    if parsed.username:
        params["username"] = parsed.username
    if parsed.scheme == "rediss":
        params["ssl"] = True
    return params


def lsh_basename(tenant_id: UUID, scheme_fp: str) -> bytes:
    return f"lsh:{tenant_id}:{scheme_fp}:".encode()


def build_lsh(settings: Settings, tenant_id: UUID, scheme_fp: str) -> MinHashLSH:
    storage_config = {
        "type": "redis",
        "redis": _redis_params(settings.redis_lsh_url),
        "basename": lsh_basename(tenant_id, scheme_fp),
    }
    return MinHashLSH(
        threshold=settings.minhash_threshold,
        num_perm=settings.minhash_num_perm,
        storage_config=storage_config,
    )


def index_signature(lsh: MinHashLSH, version_id: UUID, mh: MinHash) -> None:
    lsh.insert(str(version_id), mh)


def query_candidates(lsh: MinHashLSH, mh: MinHash, exclude_version_id: UUID) -> list[UUID]:
    exclude = str(exclude_version_id)
    out: list[UUID] = []
    for key in lsh.query(mh):
        if key == exclude:
            continue
        try:
            out.append(UUID(str(key)))
        except ValueError:
            continue
    return out


def lsh_has_data(settings: Settings, tenant_id: UUID, scheme_fp: str) -> bool:
    client = redis.Redis.from_url(settings.redis_lsh_url)
    prefix = lsh_basename(tenant_id, scheme_fp).decode("utf-8")
    try:
        for _ in client.scan_iter(match=f"{prefix}*", count=10):
            return True
        return False
    finally:
        client.close()


def rebuild_lsh(session, settings: Settings, tenant_id: UUID, scheme_fp: str) -> int:
    from rag.storage import repositories as repo

    client = redis.Redis.from_url(settings.redis_lsh_url)
    prefix = lsh_basename(tenant_id, scheme_fp).decode("utf-8")
    deleted = 0
    try:
        for key in client.scan_iter(match=f"{prefix}*"):
            client.delete(key)
            deleted += 1
    finally:
        client.close()
    lsh = build_lsh(settings, tenant_id, scheme_fp)
    count = 0
    for row in repo.list_minhash_signatures(session, tenant_id, scheme_fp):
        mh = deserialize_minhash(bytes(row.signature), settings)
        index_signature(lsh, row.version_id, mh)
        count += 1
    return count
