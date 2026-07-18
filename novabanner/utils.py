from __future__ import annotations

import hashlib
import math


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def stable_float(key: str, seed: int = 0) -> float:
    payload = f"{seed}:{key}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:12], 16) / float(16**12 - 1)


def style_match_score(style_a: str, style_b: str) -> float:
    return 1.0 if style_a == style_b else 0.35
