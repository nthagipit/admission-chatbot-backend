from __future__ import annotations

from typing import Any


class ChunkingPreprocessor:
    """
    Preserve original block order and section headings.
    Heading blocks update section context; they are not silently discarded.
    """

    def process(self, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared = []
        current_section = None

        for block in blocks:
            kind = block.get("type")
            if kind == "heading":
                current_section = str(block.get("content") or "").strip() or current_section
                prepared.append({
                    **block,
                    "section": block.get("section") or current_section,
                    "is_context_heading": True,
                })
                continue

            copied = dict(block)
            copied["section"] = copied.get("section") or current_section
            prepared.append(copied)

        return prepared
