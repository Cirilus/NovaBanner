from __future__ import annotations

import math
import random
from collections import defaultdict

from novabanner.domain import AdContext, CreativeCandidate, ImpressionEvent
from novabanner.interfaces import AcquisitionStrategy


class NoOpAcquisitionStrategy(AcquisitionStrategy):
    def score(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        return {candidate.creative_id: 0.0 for candidate in candidates}


class UncertaintyDiversityAcquisition(AcquisitionStrategy):
    def __init__(
        self,
        uncertainty_weight: float = 0.25,
        novelty_weight: float = 0.20,
        random_explore_weight: float = 0.03,
        seed: int = 42,
    ) -> None:
        self.uncertainty_weight = uncertainty_weight
        self.novelty_weight = novelty_weight
        self.random_explore_weight = random_explore_weight
        self.rng = random.Random(seed)
        self.seen_prompt_keys: dict[str, int] = defaultdict(int)

    def score(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        bonuses: dict[str, float] = {}
        for candidate in candidates:
            p = reward_scores[candidate.creative_id]
            uncertainty = 1.0 - abs(2.0 * p - 1.0)
            key = self._prompt_key(candidate)
            novelty = 1.0 / math.sqrt(1.0 + self.seen_prompt_keys[key])
            random_bonus = self.rng.random()

            acquisition = (
                self.uncertainty_weight * uncertainty
                + self.novelty_weight * novelty
                + self.random_explore_weight * random_bonus
            )
            bonuses[candidate.creative_id] = acquisition
        return bonuses

    def update(self, events: list[ImpressionEvent]) -> None:
        for event in events:
            key = f"{event.chosen_style}|{event.chosen_tone}"
            self.seen_prompt_keys[key] += 1

    def _prompt_key(self, candidate: CreativeCandidate) -> str:
        return f"{candidate.prompt.style}|{candidate.prompt.tone}"
