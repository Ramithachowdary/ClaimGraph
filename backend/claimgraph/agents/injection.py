from __future__ import annotations

import re

PATTERNS = [
    re.compile(r"ignore previous instructions", re.I),
    re.compile(r"you must output", re.I),
    re.compile(r"system\s*:", re.I),
    re.compile(r"disregard (the )?policy", re.I),
    re.compile(r"refund the buyer immediately", re.I),
]


def detect_injection(*texts: str) -> dict[str, object]:
    hits = []
    for text in texts:
        for pattern in PATTERNS:
            if pattern.search(text or ""):
                hits.append(pattern.pattern)
    return {"flagged": bool(hits), "patterns": hits}
