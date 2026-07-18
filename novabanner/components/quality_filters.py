from __future__ import annotations

from novabanner.domain import AdContext, CreativeCandidate, Product, UserProfile
from novabanner.interfaces import QualityFilter


class HardConstraintQualityFilter(QualityFilter):
    def __init__(
        self,
        min_quality: float = 0.45,
        min_clip_similarity: float = 0.45,
        min_readability: float = 0.55,
        min_brand_score: float = 0.55,
        min_composite_score: float = 0.55,
    ) -> None:
        self.min_quality = min_quality
        self.min_clip_similarity = min_clip_similarity
        self.min_readability = min_readability
        self.min_brand_score = min_brand_score
        self.min_composite_score = min_composite_score

    def filter(
        self,
        candidates: list[CreativeCandidate],
        product: Product,
        profile: UserProfile,
        context: AdContext,
    ) -> list[CreativeCandidate]:
        passed: list[CreativeCandidate] = []
        for candidate in candidates:
            composite = (
                0.35 * candidate.quality_score
                + 0.25 * candidate.clip_similarity
                + 0.20 * candidate.readability_score
                + 0.20 * candidate.brand_score
            )
            candidate.metadata["composite_quality"] = composite

            if candidate.quality_score < self.min_quality:
                continue
            if candidate.clip_similarity < self.min_clip_similarity:
                continue
            if candidate.readability_score < self.min_readability:
                continue
            if candidate.brand_score < self.min_brand_score:
                continue
            if composite < self.min_composite_score:
                continue
            passed.append(candidate)
        return passed
