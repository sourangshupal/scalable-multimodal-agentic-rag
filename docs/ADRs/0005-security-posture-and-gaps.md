# ADR 0005 — Security posture for the demo build

Status: Accepted with documented gaps.

Decision: Authoritative tenant/ACL derivation is server-side from bearer token + PostgreSQL grants; Qdrant filters are built only by trusted code from resolved snapshot versions. Evidence is revalidated against current grants/non-deleted lifecycle before leaving retrieval and again before artifact streaming/finalization. Demo auth (`AUTH_MODE=demo`) is refused when `APP_ENV=production`; production also refuses default/missing secrets. Agent tools are a typed allowlist (no SQL/shell/eval/URL fetch); calculator parses Decimals only; content/tool output is untrusted. Logs redact secret-like keys and bearer tokens; traces are metadata/sanitized decisions only (no hidden chain-of-thought); SSE closes on revocation.

Known gaps (see docs/STATUS.md): PostgreSQL row-level security with per-transaction tenant context is not enabled (composite tenant FKs + application checks + cross-tenant tests are used); `token_map` bearer tokens are a static local stand-in for a real OIDC/token verifier; LangGraph POSTGRES checkpointer not wired into the API process (durable query_runs/query_evidence persistence is used).
