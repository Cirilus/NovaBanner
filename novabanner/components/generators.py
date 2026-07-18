from __future__ import annotations

import math
import random

from novabanner.domain import AdContext, CreativeCandidate, Product, PromptSpec, UserProfile
from novabanner.interfaces import CreativeGenerator
from novabanner.utils import clamp, style_match_score


class SimulatedDiffusionGenerator(CreativeGenerator):
    """Generate deterministic synthetic quality signals without rendering images."""

    def __init__(
        self,
        quality_noise: float = 0.12,
        clip_noise: float = 0.12,
        readability_noise: float = 0.10,
        brand_noise: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.quality_noise = quality_noise
        self.clip_noise = clip_noise
        self.readability_noise = readability_noise
        self.brand_noise = brand_noise
        self.rng = random.Random(seed)

    def generate(
        self,
        product: Product,
        profile: UserProfile,
        context: AdContext,
        prompts: list[PromptSpec],
        candidates_per_prompt: int,
    ) -> list[CreativeCandidate]:
        candidates: list[CreativeCandidate] = []
        for prompt in prompts:
            for local_idx in range(candidates_per_prompt):
                creative_id = f"{context.request_id}-{prompt.prompt_id}-{local_idx}"
                profile_match = style_match_score(prompt.style, context.segment.style)

                quality = clamp(
                    product.base_attractiveness
                    + context.segment.quality_bias
                    + 0.20 * profile_match
                    + self.rng.gauss(0.0, self.quality_noise),
                    0.01,
                    0.99,
                )
                clip = clamp(
                    0.55
                    + 0.25 * profile_match
                    + self.rng.gauss(0.0, self.clip_noise),
                    0.01,
                    0.99,
                )
                readability = clamp(
                    0.60 + self.rng.gauss(0.0, self.readability_noise),
                    0.01,
                    0.99,
                )
                brand = clamp(
                    0.65 + self.rng.gauss(0.0, self.brand_noise),
                    0.01,
                    0.99,
                )

                candidates.append(
                    CreativeCandidate(
                        creative_id=creative_id,
                        product_id=product.product_id,
                        prompt=prompt,
                        quality_score=quality,
                        clip_similarity=clip,
                        readability_score=readability,
                        brand_score=brand,
                        profile_match_score=profile_match,
                        metadata={
                            "style": prompt.style,
                            "tone": prompt.tone,
                            "prompt_text": prompt.text,
                            "image_id": product.image_id,
                            "toxicity_risk": clamp(
                                0.08 + self.rng.gauss(0.0, 0.05) + 0.06 * (1.0 - profile_match),
                                0.0,
                                1.0,
                            ),
                        },
                    )
                )
        return candidates


class CriteoActionGenerator(CreativeGenerator):
    """Binary action generator for replay on logged treatment/control datasets."""

    def __init__(
        self,
        base_quality: float = 0.72,
        treatment_lift: float = 0.03,
    ) -> None:
        self.base_quality = base_quality
        self.treatment_lift = treatment_lift

    def generate(
        self,
        product: Product,
        profile: UserProfile,
        context: AdContext,
        prompts: list[PromptSpec],
        candidates_per_prompt: int,
    ) -> list[CreativeCandidate]:
        feature_values = [
            value
            for key, value in context.features.items()
            if key.startswith("criteo_f")
        ]
        mean_signal = 0.0
        if feature_values:
            mean_signal = sum(math.tanh(value) for value in feature_values) / len(feature_values)

        template_prompt = prompts[0] if prompts else PromptSpec(
            prompt_id=f"prompt-{context.request_id}",
            text="Criteo replay prompt",
            style=context.segment.style,
            tone=context.segment.tone,
            palette=context.segment.palette,
            cta="Подробнее",
            keywords=("criteo", "uplift"),
        )

        candidates: list[CreativeCandidate] = []
        for action in (0, 1):
            lift = self.treatment_lift if action == 1 else 0.0
            quality = clamp(self.base_quality + 0.06 * mean_signal + lift, 0.40, 0.99)
            clip = clamp(0.70 + 0.03 * action + 0.03 * mean_signal, 0.40, 0.99)
            readability = clamp(0.78 + 0.02 * action, 0.40, 0.99)
            brand = clamp(0.76 + 0.01 * mean_signal, 0.40, 0.99)

            candidates.append(
                CreativeCandidate(
                    creative_id=f"action_{action}",
                    product_id=product.product_id,
                    prompt=template_prompt,
                    quality_score=quality,
                    clip_similarity=clip,
                    readability_score=readability,
                    brand_score=brand,
                    profile_match_score=1.0,
                    metadata={
                        "action": action,
                        "style": template_prompt.style,
                        "tone": template_prompt.tone,
                        "toxicity_risk": 0.05,
                    },
                )
            )
        return candidates
