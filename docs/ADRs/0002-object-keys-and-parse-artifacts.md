# ADR 0002 — Immutable tenant-scoped object keys and parse artifacts

Status: Accepted (M1–M2).

Decision: Store objects only under server-generated keys (`tenants/{tenant}/blobs/{sha256}/source`, `tenants/{tenant}/parse/{sha}/{parser_fp}/...`, `tenants/{tenant}/versions/{version_id}/manifest.json`, `tenants/{tenant}/embeddings/{model_fp}/{modality}/{input_hash}.bin`) in a private bucket. Parse artifacts are cached by `(tenant, blob, parser_fp)` and immutable; the parse manifest carries page/table/figure keys plus warnings. Parse artifacts are shared only within a tenant (same bytes under a new logical source reuses them), while version manifests, chunk rows and Qdrant point IDs are version-scoped.

Consequences: Cross-tenant isolation is structural in keys; purging is by exact tenant/version IDs; reprocessing is triggered by parser fingerprint changes; tokenizer/chunker/embedder fingerprints live in `document_versions` and embedding cache keys.
