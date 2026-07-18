"""Derived metrics (ECE, PSI, diversity, coverage, etc.) used by collect_metrics.py."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def load_events(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return events
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def expected_calibration_error(
    events: Iterable[dict[str, Any]], num_bins: int = 10
) -> float:
    events = list(events)
    if not events:
        return float("nan")
    preds = np.asarray([float(ev.get("predicted_ctr", 0.0)) for ev in events])
    obs = np.asarray([float(ev.get("reward", 0)) for ev in events])
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    indices = np.clip(np.digitize(preds, bins) - 1, 0, num_bins - 1)
    n = len(events)
    ece = 0.0
    for bin_idx in range(num_bins):
        mask = indices == bin_idx
        count = int(mask.sum())
        if count == 0:
            continue
        avg_pred = preds[mask].mean()
        avg_obs = obs[mask].mean()
        ece += (count / n) * abs(avg_pred - avg_obs)
    return float(ece)


def calibration_curve(
    events: Iterable[dict[str, Any]], num_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    events = list(events)
    if not events:
        return np.array([]), np.array([]), np.array([])
    preds = np.asarray([float(ev.get("predicted_ctr", 0.0)) for ev in events])
    obs = np.asarray([float(ev.get("reward", 0)) for ev in events])
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    indices = np.clip(np.digitize(preds, bins) - 1, 0, num_bins - 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    observed = np.full(num_bins, np.nan)
    counts = np.zeros(num_bins, dtype=int)
    for bin_idx in range(num_bins):
        mask = indices == bin_idx
        count = int(mask.sum())
        counts[bin_idx] = count
        if count == 0:
            continue
        observed[bin_idx] = float(obs[mask].mean())
    return centers, observed, counts


def cumulative_regret(events: Iterable[dict[str, Any]]) -> np.ndarray:
    events = list(events)
    if not events:
        return np.array([])
    regret = np.asarray([float(ev.get("regret", 0.0)) for ev in events])
    return np.cumsum(regret)


def moving_ctr(events: Iterable[dict[str, Any]], window: int = 200) -> np.ndarray:
    events = list(events)
    if not events:
        return np.array([])
    rewards = np.asarray([float(ev.get("reward", 0)) for ev in events])
    if window <= 0:
        window = 1
    window = min(window, len(rewards))
    kernel = np.ones(window) / window
    return np.convolve(rewards, kernel, mode="valid")


def diversity_score(events: Iterable[dict[str, Any]]) -> float:
    events = list(events)
    if not events:
        return float("nan")
    pairs = [f"{ev.get('chosen_style','')}|{ev.get('chosen_tone','')}" for ev in events]
    counts = Counter(pairs)
    total = sum(counts.values())
    entropy = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            entropy -= p * math.log(p, 2)
    return float(entropy)


def coverage_ratio(events: Iterable[dict[str, Any]]) -> float:
    events = list(events)
    if not events:
        return float("nan")
    unique = {ev.get("chosen_creative_id", "") for ev in events}
    return float(len(unique) / len(events))


def population_stability_index(
    events: Iterable[dict[str, Any]], num_bins: int = 10
) -> float:
    events = list(events)
    if len(events) < 8:
        return float("nan")
    preds = np.asarray([float(ev.get("predicted_ctr", 0.0)) for ev in events])
    n = len(preds)
    first = preds[: n // 4]
    last = preds[-n // 4 :]
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    eps = 1e-6
    p_first, _ = np.histogram(first, bins=bins)
    p_last, _ = np.histogram(last, bins=bins)
    p_first_norm = p_first / max(1, p_first.sum())
    p_last_norm = p_last / max(1, p_last.sum())
    psi = float(
        np.sum(
            (p_first_norm - p_last_norm)
            * np.log((p_first_norm + eps) / (p_last_norm + eps))
        )
    )
    return psi


def violation_fractions(events: Iterable[dict[str, Any]]) -> dict[str, float]:
    events = list(events)
    if not events:
        return {
            "brand_violation_rate": float("nan"),
            "readability_violation_rate": float("nan"),
            "clip_violation_rate": float("nan"),
            "toxicity_violation_rate": float("nan"),
        }
    keys = ["brand_violation", "readability_violation", "clip_violation", "toxicity_violation"]
    out: dict[str, float] = {}
    for key in keys:
        out[f"{key}_rate"] = float(
            sum(1 for ev in events if (ev.get("model_features", {}) or {}).get(key, 0.0) > 0.0)
            / len(events)
        )
    return out
