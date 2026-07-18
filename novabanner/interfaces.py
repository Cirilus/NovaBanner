from __future__ import annotations

from abc import ABC, abstractmethod

from novabanner.domain import (
    AdContext,
    BanditDecision,
    CreativeCandidate,
    ImpressionEvent,
    Product,
    PromptSpec,
    UserProfile,
)


class UserProfiler(ABC):
    @abstractmethod
    def build_profile(self, context: AdContext) -> UserProfile:
        raise NotImplementedError


class PromptModel(ABC):
    @abstractmethod
    def build_prompts(
        self,
        product: Product,
        profile: UserProfile,
        context: AdContext,
        prompts_per_round: int,
    ) -> list[PromptSpec]:
        raise NotImplementedError

    def update(self, events: list[ImpressionEvent]) -> None:
        return


class CreativeGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        product: Product,
        profile: UserProfile,
        context: AdContext,
        prompts: list[PromptSpec],
        candidates_per_prompt: int,
    ) -> list[CreativeCandidate]:
        raise NotImplementedError


class QualityFilter(ABC):
    @abstractmethod
    def filter(
        self,
        candidates: list[CreativeCandidate],
        product: Product,
        profile: UserProfile,
        context: AdContext,
    ) -> list[CreativeCandidate]:
        raise NotImplementedError


class RewardModel(ABC):
    @abstractmethod
    def predict(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
    ) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def update(self, events: list[ImpressionEvent]) -> None:
        raise NotImplementedError


class BanditPolicy(ABC):
    @abstractmethod
    def select(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        scores: dict[str, float],
    ) -> BanditDecision:
        raise NotImplementedError

    @abstractmethod
    def update(self, event: ImpressionEvent) -> None:
        raise NotImplementedError


class ClickSimulator(ABC):
    @abstractmethod
    def expected_ctr(
        self,
        context: AdContext,
        product: Product,
        candidate: CreativeCandidate,
    ) -> float:
        raise NotImplementedError

    @abstractmethod
    def sample_reward(
        self,
        context: AdContext,
        product: Product,
        candidate: CreativeCandidate,
    ) -> tuple[int, float]:
        raise NotImplementedError


class ConstraintScorer(ABC):
    @abstractmethod
    def adjust_scores(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        base_scores: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        raise NotImplementedError

    def update(self, events: list[ImpressionEvent]) -> None:
        return


class UpliftModel(ABC):
    @abstractmethod
    def predict(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        raise NotImplementedError

    def update(self, events: list[ImpressionEvent]) -> None:
        return


class AcquisitionStrategy(ABC):
    @abstractmethod
    def score(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        reward_scores: dict[str, float],
    ) -> dict[str, float]:
        raise NotImplementedError

    def update(self, events: list[ImpressionEvent]) -> None:
        return
