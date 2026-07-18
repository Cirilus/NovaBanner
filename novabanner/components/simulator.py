from __future__ import annotations

import random

from novabanner.domain import AdContext, CreativeCandidate, Product
from novabanner.interfaces import ClickSimulator
from novabanner.utils import clamp, sigmoid


class SyntheticClickSimulator(ClickSimulator):
    def __init__(
        self,
        base_bias: float = -2.3,
        weights: dict[str, float] | None = None,
        placement_bias: dict[str, float] | None = None,
        device_bias: dict[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.base_bias = base_bias
        self.weights = weights or {
            "quality": 1.8,
            "clip": 1.5,
            "readability": 1.1,
            "brand": 0.9,
            "match": 0.8,
            "attractiveness": 1.3,
        }
        self.placement_bias = placement_bias or {}
        self.device_bias = device_bias or {}
        self.rng = random.Random(seed)

    def expected_ctr(
        self,
        context: AdContext,
        product: Product,
        candidate: CreativeCandidate,
    ) -> float:
        logit = self.base_bias
        logit += self.weights.get("quality", 0.0) * candidate.quality_score
        logit += self.weights.get("clip", 0.0) * candidate.clip_similarity
        logit += self.weights.get("readability", 0.0) * candidate.readability_score
        logit += self.weights.get("brand", 0.0) * candidate.brand_score
        logit += self.weights.get("match", 0.0) * candidate.profile_match_score
        logit += self.weights.get("attractiveness", 0.0) * product.base_attractiveness
        logit += context.segment.ctr_bias
        logit += self.placement_bias.get(context.placement, 0.0)
        logit += self.device_bias.get(context.device, 0.0)

        return clamp(sigmoid(logit), 0.001, 0.999)

    def sample_reward(
        self,
        context: AdContext,
        product: Product,
        candidate: CreativeCandidate,
    ) -> tuple[int, float]:
        true_ctr = self.expected_ctr(context=context, product=product, candidate=candidate)
        reward = 1 if self.rng.random() < true_ctr else 0
        return reward, true_ctr
