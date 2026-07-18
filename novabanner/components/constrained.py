from __future__ import annotations

from collections import defaultdict

from novabanner.domain import AdContext, CreativeCandidate, ImpressionEvent
from novabanner.interfaces import ConstraintScorer


class NoOpConstraintScorer(ConstraintScorer):
    def adjust_scores(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        base_scores: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        diagnostics = {
            candidate.creative_id: {
                "penalty": 0.0,
                "violation": 0.0,
                "feasible": 1.0,
                "brand_violation": 0.0,
                "readability_violation": 0.0,
                "clip_violation": 0.0,
                "toxicity_violation": 0.0,
            }
            for candidate in candidates
        }
        return dict(base_scores), diagnostics


class LagrangianConstraintScorer(ConstraintScorer):
    def __init__(
        self,
        min_brand_score: float = 0.60,
        min_readability: float = 0.60,
        min_clip_similarity: float = 0.55,
        max_toxicity_risk: float = 0.30,
        lambda_brand: float = 1.2,
        lambda_readability: float = 1.0,
        lambda_clip: float = 0.8,
        lambda_toxicity: float = 1.4,
        strict_feasible_only: bool = False,
        adaptive_lagrange: bool = False,
        adaptation_rate: float = 0.01,
    ) -> None:
        self.min_brand_score = min_brand_score
        self.min_readability = min_readability
        self.min_clip_similarity = min_clip_similarity
        self.max_toxicity_risk = max_toxicity_risk
        self.strict_feasible_only = strict_feasible_only
        self.adaptive_lagrange = adaptive_lagrange
        self.adaptation_rate = adaptation_rate

        self.lambdas: dict[str, float] = {
            "brand": lambda_brand,
            "readability": lambda_readability,
            "clip": lambda_clip,
            "toxicity": lambda_toxicity,
        }
        self.violation_history: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))

    def adjust_scores(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        base_scores: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        adjusted = dict(base_scores)
        diagnostics: dict[str, dict[str, float]] = {}

        for candidate in candidates:
            violations = self._violations(candidate)
            penalty = sum(self.lambdas[name] * value for name, value in violations.items())
            total_violation = sum(violations.values())
            feasible = 1.0 if total_violation <= 1e-8 else 0.0

            score = base_scores[candidate.creative_id] - penalty
            if self.strict_feasible_only and feasible == 0.0:
                score = -1e9
            adjusted[candidate.creative_id] = score

            diagnostics[candidate.creative_id] = {
                "penalty": penalty,
                "violation": total_violation,
                "feasible": feasible,
                "brand_violation": violations["brand"],
                "readability_violation": violations["readability"],
                "clip_violation": violations["clip"],
                "toxicity_violation": violations["toxicity"],
            }

        return adjusted, diagnostics

    def update(self, events: list[ImpressionEvent]) -> None:
        if not self.adaptive_lagrange:
            return

        for event in events:
            for key in ("brand", "readability", "clip", "toxicity"):
                feature_name = f"{key}_violation"
                if feature_name not in event.model_features:
                    continue
                value = event.model_features[feature_name]
                total, count = self.violation_history[key]
                self.violation_history[key] = (total + value, count + 1)

        for key in ("brand", "readability", "clip", "toxicity"):
            total, count = self.violation_history[key]
            if count == 0:
                continue
            avg_violation = total / count
            self.lambdas[key] = max(0.0, self.lambdas[key] + self.adaptation_rate * avg_violation)

    def _violations(self, candidate: CreativeCandidate) -> dict[str, float]:
        toxicity = float(candidate.metadata.get("toxicity_risk", 0.0))
        return {
            "brand": max(0.0, self.min_brand_score - candidate.brand_score),
            "readability": max(0.0, self.min_readability - candidate.readability_score),
            "clip": max(0.0, self.min_clip_similarity - candidate.clip_similarity),
            "toxicity": max(0.0, toxicity - self.max_toxicity_risk),
        }
