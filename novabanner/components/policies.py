from __future__ import annotations

import random
from collections import defaultdict

from novabanner.domain import AdContext, BanditDecision, CreativeCandidate, ImpressionEvent
from novabanner.interfaces import BanditPolicy


class ThompsonSamplingPolicy(BanditPolicy):
    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        propensity_mc_samples: int = 256,
        seed: int = 42,
    ) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.propensity_mc_samples = propensity_mc_samples
        self.rng = random.Random(seed)
        self.alpha: dict[str, float] = defaultdict(lambda: prior_alpha)
        self.beta: dict[str, float] = defaultdict(lambda: prior_beta)

    def select(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        scores: dict[str, float],
    ) -> BanditDecision:
        sampled = {
            c.creative_id: self.rng.betavariate(self.alpha[c.creative_id], self.beta[c.creative_id])
            for c in candidates
        }
        chosen_id = max(sampled, key=sampled.get)
        propensity = self._estimate_propensity([c.creative_id for c in candidates], chosen_id)
        return BanditDecision(
            creative_id=chosen_id,
            policy_name="thompson_sampling",
            propensity=propensity,
        )

    def update(self, event: ImpressionEvent) -> None:
        self.alpha[event.chosen_creative_id] += float(event.reward)
        self.beta[event.chosen_creative_id] += 1.0 - float(event.reward)

    def _estimate_propensity(self, action_ids: list[str], chosen_id: str) -> float:
        chosen_count = 0
        for _ in range(self.propensity_mc_samples):
            sampled = {
                action_id: self.rng.betavariate(self.alpha[action_id], self.beta[action_id])
                for action_id in action_ids
            }
            if max(sampled, key=sampled.get) == chosen_id:
                chosen_count += 1
        propensity = chosen_count / float(self.propensity_mc_samples)
        return max(propensity, 1e-3)


class EpsilonGreedyPolicy(BanditPolicy):
    def __init__(self, epsilon: float = 0.1, seed: int = 42) -> None:
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q_value: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    def select(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        scores: dict[str, float],
    ) -> BanditDecision:
        action_ids = [c.creative_id for c in candidates]
        best_id = max(action_ids, key=lambda action_id: self.q_value[action_id])

        if self.rng.random() < self.epsilon:
            chosen_id = self.rng.choice(action_ids)
            propensity = 1.0 / len(action_ids)
        else:
            chosen_id = best_id
            propensity = (1.0 - self.epsilon) + self.epsilon / len(action_ids)

        return BanditDecision(
            creative_id=chosen_id,
            policy_name="epsilon_greedy",
            propensity=max(propensity, 1e-3),
        )

    def update(self, event: ImpressionEvent) -> None:
        action_id = event.chosen_creative_id
        self.counts[action_id] += 1
        n = self.counts[action_id]
        prev = self.q_value[action_id]
        self.q_value[action_id] = prev + (float(event.reward) - prev) / n


class RandomPolicy(BanditPolicy):
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def select(
        self,
        context: AdContext,
        candidates: list[CreativeCandidate],
        scores: dict[str, float],
    ) -> BanditDecision:
        action_ids = [c.creative_id for c in candidates]
        chosen_id = self.rng.choice(action_ids)
        propensity = 1.0 / len(action_ids)
        return BanditDecision(
            creative_id=chosen_id,
            policy_name="random_control",
            propensity=propensity,
        )

    def update(self, event: ImpressionEvent) -> None:
        return
