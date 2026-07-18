from __future__ import annotations

import math
import random

from novabanner.domain import ImpressionEvent


def ctr(events: list[ImpressionEvent]) -> float:
    if not events:
        return 0.0
    clicks = sum(event.reward for event in events)
    return clicks / float(len(events))


def logloss(events: list[ImpressionEvent], eps: float = 1e-15) -> float:
    if not events:
        return 0.0
    total = 0.0
    for event in events:
        p = min(max(event.predicted_ctr, eps), 1.0 - eps)
        y = float(event.reward)
        total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
    return total / len(events)


def brier_score(events: list[ImpressionEvent]) -> float:
    if not events:
        return 0.0
    total = 0.0
    for event in events:
        total += (event.predicted_ctr - float(event.reward)) ** 2
    return total / len(events)


def auc_roc(events: list[ImpressionEvent]) -> float | None:
    if not events:
        return None

    values = [(event.predicted_ctr, event.reward) for event in events]
    positives = sum(label for _, label in values)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        return None

    sorted_values = sorted(values, key=lambda item: item[0])
    ranks: list[float] = [0.0] * len(sorted_values)

    idx = 0
    while idx < len(sorted_values):
        j = idx
        while j + 1 < len(sorted_values) and sorted_values[j + 1][0] == sorted_values[idx][0]:
            j += 1
        avg_rank = (idx + j + 2) / 2.0
        for k in range(idx, j + 1):
            ranks[k] = avg_rank
        idx = j + 1

    rank_sum_positive = sum(rank for rank, (_, label) in zip(ranks, sorted_values) if label == 1)
    auc = (rank_sum_positive - positives * (positives + 1) / 2.0) / (positives * negatives)
    return auc


def ips(events: list[ImpressionEvent]) -> float:
    if not events:
        return 0.0
    total = 0.0
    for event in events:
        if event.chosen_creative_id != event.target_creative_id:
            continue
        total += event.reward / max(event.propensity, 1e-8)
    return total / len(events)


def snips(events: list[ImpressionEvent]) -> float:
    if not events:
        return 0.0
    numerator = 0.0
    denominator = 0.0
    for event in events:
        if event.chosen_creative_id != event.target_creative_id:
            continue
        weight = 1.0 / max(event.propensity, 1e-8)
        numerator += event.reward * weight
        denominator += weight
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def mean_regret(events: list[ImpressionEvent]) -> float:
    if not events:
        return 0.0
    regret = sum(max(0.0, event.best_true_ctr - event.true_ctr) for event in events)
    return regret / len(events)


def uplift(control_events: list[ImpressionEvent], treatment_events: list[ImpressionEvent]) -> float | None:
    control_ctr = ctr(control_events)
    if control_ctr == 0.0:
        return None
    treatment_ctr = ctr(treatment_events)
    return (treatment_ctr - control_ctr) / control_ctr


def wilson_interval(
    successes: int,
    trials: int,
    z: float = 1.959963984540054,
) -> dict[str, float]:
    if trials <= 0:
        return {"lower": 0.0, "upper": 0.0}
    phat = successes / trials
    denominator = 1.0 + (z * z) / trials
    center = phat + (z * z) / (2.0 * trials)
    margin = z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * trials)) / trials)
    return {
        "lower": max(0.0, (center - margin) / denominator),
        "upper": min(1.0, (center + margin) / denominator),
    }


def doubly_robust(events: list[ImpressionEvent]) -> float:
    if not events:
        return 0.0
    total = 0.0
    for event in events:
        direct = event.estimated_target_reward
        correction = 0.0
        if event.chosen_creative_id == event.target_creative_id:
            correction = (
                event.reward - event.estimated_logged_reward
            ) / max(event.propensity, 1e-8)
        total += direct + correction
    return total / len(events)


def bootstrap_metric_interval(
    events: list[ImpressionEvent],
    metric_fn,
    num_bootstrap: int,
    seed: int,
) -> dict[str, float] | None:
    if not events or num_bootstrap <= 1:
        return None

    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(num_bootstrap):
        sample = [events[rng.randrange(len(events))] for _ in range(len(events))]
        value = metric_fn(sample)
        if value is None:
            continue
        estimates.append(float(value))

    if not estimates:
        return None

    estimates.sort()
    lower_idx = max(0, int(0.025 * len(estimates)) - 1)
    upper_idx = min(len(estimates) - 1, int(0.975 * len(estimates)))
    return {"lower": estimates[lower_idx], "upper": estimates[upper_idx]}


def bootstrap_uplift_interval(
    control_events: list[ImpressionEvent],
    treatment_events: list[ImpressionEvent],
    num_bootstrap: int,
    seed: int,
) -> dict[str, float] | None:
    if not control_events or not treatment_events or num_bootstrap <= 1:
        return None

    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(num_bootstrap):
        control_sample = [
            control_events[rng.randrange(len(control_events))]
            for _ in range(len(control_events))
        ]
        treatment_sample = [
            treatment_events[rng.randrange(len(treatment_events))]
            for _ in range(len(treatment_events))
        ]
        value = uplift(control_sample, treatment_sample)
        if value is None:
            continue
        estimates.append(float(value))

    if not estimates:
        return None

    estimates.sort()
    lower_idx = max(0, int(0.025 * len(estimates)) - 1)
    upper_idx = min(len(estimates) - 1, int(0.975 * len(estimates)))
    return {"lower": estimates[lower_idx], "upper": estimates[upper_idx]}
