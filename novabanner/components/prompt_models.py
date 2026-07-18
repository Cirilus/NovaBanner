from __future__ import annotations

import random
from collections import defaultdict

from novabanner.domain import AdContext, ImpressionEvent, Product, PromptSpec, UserProfile
from novabanner.interfaces import PromptModel


class TemplatePromptModel(PromptModel):
    def __init__(
        self,
        ctas: list[str],
        fallback_styles: list[str],
        fallback_tones: list[str],
        max_keywords: int = 4,
        seed: int = 42,
    ) -> None:
        if not ctas:
            raise ValueError("ctas must contain at least one value")
        self.ctas = ctas
        self.fallback_styles = fallback_styles
        self.fallback_tones = fallback_tones
        self.max_keywords = max_keywords
        self.rng = random.Random(seed)
        self.style_reward: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))

    def build_prompts(
        self,
        product: Product,
        profile: UserProfile,
        context: AdContext,
        prompts_per_round: int,
    ) -> list[PromptSpec]:
        candidates_styles = [context.segment.style, *self.fallback_styles]
        candidates_tones = [context.segment.tone, *self.fallback_tones]

        prompts: list[PromptSpec] = []
        for idx in range(prompts_per_round):
            style = self._choose_style(candidates_styles)
            tone = candidates_tones[idx % len(candidates_tones)]
            cta = self.ctas[idx % len(self.ctas)]
            keywords = self._keywords(product, context)
            text = (
                f"Product: {product.title}, category={product.category}. "
                f"User segment: {context.segment.segment_id}. "
                f"Style: {style}, palette={','.join(context.segment.palette)}. "
                f"Tone: {tone}. CTA: {cta}. "
                "Constraints: keep product unchanged, avoid text artifacts, high contrast."
            )
            prompts.append(
                PromptSpec(
                    prompt_id=f"prompt-{context.request_id}-{idx}",
                    text=text,
                    style=style,
                    tone=tone,
                    palette=context.segment.palette,
                    cta=cta,
                    keywords=keywords,
                )
            )
        return prompts

    def update(self, events: list[ImpressionEvent]) -> None:
        for event in events:
            reward_sum, count = self.style_reward[event.chosen_style]
            self.style_reward[event.chosen_style] = (reward_sum + float(event.reward), count + 1)

    def _choose_style(self, candidate_styles: list[str]) -> str:
        scored: list[tuple[float, str]] = []
        for style in candidate_styles:
            reward_sum, count = self.style_reward[style]
            bonus = reward_sum / count if count else 0.0
            scored.append((bonus + self.rng.random() * 0.05, style))
        scored.sort(reverse=True)
        return scored[0][1]

    def _keywords(self, product: Product, context: AdContext) -> tuple[str, ...]:
        tokens = [
            product.category,
            context.segment.segment_id,
            context.placement,
            context.device,
            context.segment.style,
            context.segment.tone,
        ]
        unique = []
        for token in tokens:
            if token not in unique:
                unique.append(token)
        return tuple(unique[: self.max_keywords])
