from __future__ import annotations

from novabanner.domain import AdContext, UserProfile
from novabanner.interfaces import UserProfiler
from novabanner.utils import stable_float


class SimpleEmbeddingProfiler(UserProfiler):
    def __init__(self, embedding_dim: int = 8, seed: int = 42) -> None:
        self.embedding_dim = embedding_dim
        self.seed = seed

    def build_profile(self, context: AdContext) -> UserProfile:
        embedding = []
        for idx in range(self.embedding_dim):
            key = f"{context.user_id}:{context.segment.segment_id}:{idx}"
            embedding.append(stable_float(key=key, seed=self.seed))

        preferences = {
            "style_affinity": stable_float(
                key=f"style:{context.user_id}:{context.segment.style}",
                seed=self.seed,
            ),
            "tone_affinity": stable_float(
                key=f"tone:{context.user_id}:{context.segment.tone}",
                seed=self.seed,
            ),
        }

        return UserProfile(
            user_id=context.user_id,
            segment_id=context.segment.segment_id,
            embedding=tuple(embedding),
            preferences=preferences,
        )
