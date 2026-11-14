"""Interpretação estrita de respostas da LLM."""
from __future__ import annotations

import re


def parse_label(response: str) -> str | None:
    cleaned = response.strip().lower()
    match = re.fullmatch(r'(?:label|classe)\s*:\s*["\']?(positive|negative)["\']?[.!]?|["\']?(positive|negative)["\']?[.!]?', cleaned)
    return (match.group(1) or match.group(2)) if match else None
