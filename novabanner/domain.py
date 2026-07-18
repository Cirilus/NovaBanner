from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Product:
    product_id: str
    title: str
    category: str
    image_id: str
    base_attractiveness: float = 0.5


@dataclass(frozen=True)
class Segment:
    segment_id: str
    style: str
    tone: str
    palette: tuple[str, ...]
    ctr_bias: float = 0.0
    quality_bias: float = 0.0


@dataclass(frozen=True)
class AdContext:
    request_id: str
    user_id: str
    placement: str
    device: str
    hour: int
    segment: Segment
    features: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class UserProfile:
    user_id: str
    segment_id: str
    embedding: tuple[float, ...]
    preferences: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    text: str
    style: str
    tone: str
    palette: tuple[str, ...]
    cta: str
    keywords: tuple[str, ...]


@dataclass
class CreativeCandidate:
    creative_id: str
    product_id: str
    prompt: PromptSpec
    quality_score: float
    clip_similarity: float
    readability_score: float
    brand_score: float
    profile_match_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BanditDecision:
    creative_id: str
    policy_name: str
    propensity: float


@dataclass
class ImpressionEvent:
    round_idx: int
    request_id: str
    group: str
    policy_name: str
    user_id: str
    segment_id: str
    product_id: str
    chosen_creative_id: str
    target_creative_id: str
    reward: int
    propensity: float
    predicted_ctr: float
    true_ctr: float
    best_true_ctr: float
    chosen_style: str
    chosen_tone: str
    estimated_target_reward: float = 0.0
    estimated_logged_reward: float = 0.0
    model_features: dict[str, float] = field(default_factory=dict)
    selection_score: float = 0.0
    predicted_uplift: float = 0.0
    constraint_penalty: float = 0.0
    constraint_violation: float = 0.0
    acquisition_bonus: float = 0.0
    constraint_feasible: int = 1

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["regret"] = max(0.0, self.best_true_ctr - self.true_ctr)
        return payload
