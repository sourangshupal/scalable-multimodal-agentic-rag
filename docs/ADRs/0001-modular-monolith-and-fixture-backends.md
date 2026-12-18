# ADR 0001 — Modular monolith with deterministic fixture model backends

Status: Accepted (M0–M6).

Context: The brief requires configurable local/hosted providers and forbids claiming untested model compatibility or downloading models on live API requests. This environment has no model credentials/GPU checkpoints for BGE/ColPali.

Decision: Keep API, ingestion worker, dispatcher and UI as independently deployable processes of one codebase (modular monolith) separated by ports in `rag.domain.ports` and a `ModelRegistry`. Default `*_BACKEND=fixture` implementations are deterministic hashed/lexical stand-ins (fingerprinted `fixture-*-vN`) used for tests and the offline demo. Real adapters (FlagEmbedding, FastEmbed, ColPali, OpenAI-compatible LLM/VLM) are implemented behind the same ports and lazily imported, selected via env; they are marked unvalidated-against-real-weights in STATUS.

Consequences: Tests and benchmarks are reproducible offline; fixture outputs must never be presented as semantic quality measurements. Switching a backend changes its model fingerprint, cache namespace and collection identity when required; a new collection generation/rebuild is required for dense-dimension changes.
