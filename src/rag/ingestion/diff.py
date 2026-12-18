from __future__ import annotations

from collections import Counter


def compare_multisets(
    old_items: list[tuple[str, str]], new_items: list[tuple[str, str]]
) -> dict:
    """Compare chunk manifests as multisets of (content_hash, embedding_input_hash)."""
    old_content = Counter(content for content, _ in old_items)
    new_content = Counter(content for content, _ in new_items)
    unchanged = 0
    added: list[str] = []
    removed: list[str] = []
    for content_hash, count in new_content.items():
        matched = min(old_content.get(content_hash, 0), count)
        unchanged += matched
        added.extend([content_hash] * (count - matched))
    for content_hash, count in old_content.items():
        matched = min(new_content.get(content_hash, 0), count)
        removed.extend([content_hash] * (count - matched))
    old_inputs = {input_hash for _, input_hash in old_items}
    new_inputs = [input_hash for _, input_hash in new_items]
    reused_inputs = sum(1 for input_hash in new_inputs if input_hash in old_inputs)
    return {
        "unchanged": unchanged,
        "added": len(added),
        "removed": len(removed),
        "added_content_hashes": added,
        "removed_content_hashes": removed,
        "embedding_inputs_reused": reused_inputs,
        "embedding_inputs_recomputed": len(new_inputs) - reused_inputs,
    }
