# ADR 0004 — MinIO image substitution (M0 infrastructure verification)

Status: Accepted (M0).

Context: The brief requires verifying service image availability in M0 and pinning releases/digests, never `latest`. The official `minio/minio` Docker Hub repository returned 404 ("repository does not exist or may require login") and Quay tags required auth in this environment.

Decision: Use the archived Bitnami image `bitnamilegacy/minio@sha256:451fe6858cb770cc9d0e77ba811ce287420f781c7c1b806a386f6896471a349c` (MinIO server 2025.5.24) with `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD`, pinning the digest in compose.yaml. The S3 API used by the app is unchanged; bucket creation is performed by the app's bootstrap/init step rather than `mc`.
Consequences: Reproducible local S3-compatible storage. Re-evaluate the image source before production; document license/redistribution review in deployment runbook.
