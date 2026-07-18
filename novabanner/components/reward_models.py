from __future__ import annotations

from collections import defaultdict

from novabanner.domain import AdContext, CreativeCandidate, ImpressionEvent
from novabanner.interfaces import RewardModel
from novabanner.utils import clamp, sigmoid


class OnlineLogisticRewardModel(RewardModel):
    def __init__(
        self,
        weights: dict[str, float],
        learning_rate: float = 0.03,
        initial_bias: float = -2.2,
        min_probability: float = 0.001,
        max_probability: float = 0.999,
    ) -> None:
        self.weights = weights
        self.learning_rate = learning_rate
        self.global_bias = initial_bias
        self.segment_bias: dict[str, float] = defaultdict(float)
        self.style_bias: dict[str, float] = defaultdict(float)
        self.min_probability = min_probability
        self.max_probability = max_probability

    def predict(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for candidate in candidates:
            features = self._feature_vector(context=context, candidate=candidate)
            logit = self.global_bias
            for key, value in features.items():
                logit += self.weights.get(key, 0.0) * value
            prob = clamp(sigmoid(logit), self.min_probability, self.max_probability)
            scores[candidate.creative_id] = prob
        return scores

    def update(self, events: list[ImpressionEvent]) -> None:
        for event in events:
            error = float(event.reward) - event.predicted_ctr

            self.global_bias += self.learning_rate * error
            self.segment_bias[event.segment_id] += self.learning_rate * error
            self.style_bias[event.chosen_style] += 0.5 * self.learning_rate * error

            for name, value in event.model_features.items():
                if name not in self.weights:
                    continue
                gradient = error * value
                self.weights[name] += 0.1 * self.learning_rate * gradient

    def _feature_vector(
        self,
        context: AdContext,
        candidate: CreativeCandidate,
    ) -> dict[str, float]:
        return {
            "quality": candidate.quality_score,
            "clip": candidate.clip_similarity,
            "readability": candidate.readability_score,
            "brand": candidate.brand_score,
            "match": candidate.profile_match_score,
            "attractiveness": context.features.get("product_attractiveness", 0.5),
            "segment_bias": self.segment_bias[context.segment.segment_id],
            "style_bias": self.style_bias[candidate.prompt.style],
            "hour_norm": context.features.get("hour_norm", 0.5),
        }
