from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict

from novabanner.domain import AdContext, CreativeCandidate, ImpressionEvent
from novabanner.interfaces import UpliftModel
from novabanner.utils import clamp, sigmoid


class NoOpUpliftModel(UpliftModel):
    def predict(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        return dict(reward_scores)


class SegmentControlUpliftModel(UpliftModel):
    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 20.0,
    ) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.alpha: dict[str, float] = defaultdict(lambda: prior_alpha)
        self.beta: dict[str, float] = defaultdict(lambda: prior_beta)

    def predict(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        segment = context.segment.segment_id
        control_ctr = self.alpha[segment] / (self.alpha[segment] + self.beta[segment])
        return {
            candidate.creative_id: reward_scores[candidate.creative_id] - control_ctr
            for candidate in candidates
        }

    def update(self, events: list[ImpressionEvent]) -> None:
        for event in events:
            if event.group != "control":
                continue
            segment = event.segment_id
            self.alpha[segment] += float(event.reward)
            self.beta[segment] += 1.0 - float(event.reward)


@dataclass
class _LinearState:
    bias: float
    weights: dict[str, float]


class DoublyRobustLinearUpliftModel(UpliftModel):
    """Lightweight DR-style uplift estimator for binary treatment/control logs.

    The model maintains separate linear response models for treatment and control
    and produces a candidate uplift score equal to `mu_treatment - mu_control`
    for treatment actions. Control candidates receive zero uplift so the ranking
    layer can interpret the score as incremental value over control.
    """

    def __init__(
        self,
        learning_rate: float = 0.03,
        initial_bias_treatment: float = -4.2,
        initial_bias_control: float = -4.2,
        min_probability: float = 0.001,
        max_probability: float = 0.999,
        treatment_indicator_key: str = "action",
    ) -> None:
        self.learning_rate = learning_rate
        self.min_probability = min_probability
        self.max_probability = max_probability
        self.treatment_indicator_key = treatment_indicator_key
        self.treatment_model = _LinearState(
            bias=initial_bias_treatment,
            weights=defaultdict(float),
        )
        self.control_model = _LinearState(
            bias=initial_bias_control,
            weights=defaultdict(float),
        )

    def predict(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for candidate in candidates:
            features = self._feature_vector(context=context, candidate=candidate)
            mu_treatment = self._predict_state(self.treatment_model, features)
            mu_control = self._predict_state(self.control_model, features)
            action = int(candidate.metadata.get(self.treatment_indicator_key, 1))
            scores[candidate.creative_id] = mu_treatment - mu_control if action == 1 else 0.0
        return scores

    def update(self, events: list[ImpressionEvent]) -> None:
        for event in events:
            action = int(event.model_features.get("chosen_action", 0.0))
            propensity = max(float(event.propensity), 1e-3)
            weight = 1.0 / propensity
            state = self.treatment_model if action == 1 else self.control_model
            prediction = (
                event.estimated_target_reward if action == 1 else event.estimated_logged_reward
            )
            error = (float(event.reward) - prediction) * weight

            state.bias += self.learning_rate * error
            for name, value in event.model_features.items():
                if not self._is_numeric_feature(name):
                    continue
                state.weights[name] += self.learning_rate * error * value

    def _predict_state(self, state: _LinearState, features: dict[str, float]) -> float:
        logit = state.bias
        for name, value in features.items():
            logit += state.weights[name] * value
        return clamp(sigmoid(logit), self.min_probability, self.max_probability)

    def _feature_vector(
        self,
        context: AdContext,
        candidate: CreativeCandidate,
    ) -> dict[str, float]:
        action = float(candidate.metadata.get(self.treatment_indicator_key, 0.0))
        return {
            "quality": candidate.quality_score,
            "clip": candidate.clip_similarity,
            "readability": candidate.readability_score,
            "brand": candidate.brand_score,
            "match": candidate.profile_match_score,
            "hour_norm": context.features.get("hour_norm", 0.5),
            "product_attractiveness": context.features.get("product_attractiveness", 0.5),
            "segment_ctr_bias": context.segment.ctr_bias,
            "segment_quality_bias": context.segment.quality_bias,
            "action": action,
        }

    def _is_numeric_feature(self, name: str) -> bool:
        return name in {
            "quality",
            "clip",
            "readability",
            "brand",
            "match",
            "hour_norm",
            "product_attractiveness",
            "segment_ctr_bias",
            "segment_quality_bias",
            "chosen_action",
        }
