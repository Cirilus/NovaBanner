from __future__ import annotations

import csv
import gzip
import json
import random
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from novabanner.components.policies import RandomPolicy
from novabanner.domain import AdContext, CreativeCandidate, ImpressionEvent, Product, Segment
from novabanner.interfaces import (
    AcquisitionStrategy,
    BanditPolicy,
    ClickSimulator,
    ConstraintScorer,
    CreativeGenerator,
    PromptModel,
    QualityFilter,
    RewardModel,
    UpliftModel,
    UserProfiler,
)
from novabanner.metrics import (
    auc_roc,
    bootstrap_metric_interval,
    bootstrap_uplift_interval,
    brier_score,
    ctr,
    doubly_robust,
    ips,
    logloss,
    mean_regret,
    snips,
    uplift,
    wilson_interval,
)


class BannerExperimentPipeline:
    def __init__(
        self,
        cfg: DictConfig,
        profiler: UserProfiler,
        prompt_model: PromptModel,
        generator: CreativeGenerator,
        quality_filter: QualityFilter,
        reward_model: RewardModel,
        policy: BanditPolicy,
        simulator: ClickSimulator,
        constraint_scorer: ConstraintScorer,
        uplift_model: UpliftModel,
        acquisition_strategy: AcquisitionStrategy,
    ) -> None:
        self.cfg = cfg
        self.profiler = profiler
        self.prompt_model = prompt_model
        self.generator = generator
        self.quality_filter = quality_filter
        self.reward_model = reward_model
        self.policy = policy
        self.simulator = simulator
        self.constraint_scorer = constraint_scorer
        self.uplift_model = uplift_model
        self.acquisition_strategy = acquisition_strategy

        seed = int(cfg.seed)
        self.rng = random.Random(seed)
        self.control_policy = RandomPolicy(seed=seed + 17)

        self.enable_constrained = bool(cfg.features.constrained_optimization.enabled)
        self.enable_uplift = bool(cfg.features.causal_uplift.enabled)
        self.enable_active_learning = bool(cfg.features.active_learning.enabled)

        self.uplift_reward_blend = float(cfg.features.causal_uplift.reward_blend)
        self.active_bonus_weight = float(cfg.features.active_learning.bonus_weight)

        self.products = self._load_products(cfg)
        self.segments = self._load_segments(cfg)
        self.placements = list(cfg.data.placements)
        self.devices = list(cfg.data.devices)
        self.user_pool_size = int(cfg.data.user_pool_size)

        self.data_mode = str(cfg.data.get("mode", "synthetic"))
        self.real_data_enabled = self.data_mode == "criteo_replay"
        self.replay_rows: list[dict[str, Any]] = []
        self.replay_rows_used = 0
        self.replay_rows_skipped = 0
        self.rounds_run = 0
        if self.real_data_enabled:
            self.replay_rows = self._load_criteo_rows(cfg)

        self.events: list[ImpressionEvent] = []
        self.generated_count = 0
        self.quality_pass_count = 0

    def run(self) -> dict[str, Any]:
        rounds = int(self.cfg.experiment.num_rounds)
        if self.real_data_enabled:
            rounds = min(rounds, len(self.replay_rows))
        self.rounds_run = rounds

        for round_idx in range(rounds):
            if self.real_data_enabled:
                replay_row = self.replay_rows[round_idx]
                product, segment = self._select_product_segment_from_row(replay_row, round_idx)
                context = self._build_context_from_real_row(round_idx, replay_row, segment, product)
            else:
                replay_row = None
                product = self.rng.choice(self.products)
                segment = self.rng.choice(self.segments)
                context = self._build_context(round_idx=round_idx, segment=segment, product=product)

            profile = self.profiler.build_profile(context=context)

            prompts = self.prompt_model.build_prompts(
                product=product,
                profile=profile,
                context=context,
                prompts_per_round=int(self.cfg.experiment.prompts_per_round),
            )
            candidates = self.generator.generate(
                product=product,
                profile=profile,
                context=context,
                prompts=prompts,
                candidates_per_prompt=int(self.cfg.experiment.candidates_per_prompt),
            )
            self.generated_count += len(candidates)

            passed = self.quality_filter.filter(
                candidates=candidates,
                product=product,
                profile=profile,
                context=context,
            )
            self.quality_pass_count += len(passed)
            if not passed:
                continue

            reward_scores = self.reward_model.predict(context=context, candidates=passed)
            selection_scores = dict(reward_scores)

            uplift_scores: dict[str, float] = {
                candidate.creative_id: 0.0 for candidate in passed
            }
            if self.enable_uplift:
                uplift_scores = self.uplift_model.predict(
                    context=context,
                    candidates=passed,
                    reward_scores=reward_scores,
                )
                selection_scores = {
                    candidate.creative_id: self.uplift_reward_blend
                    * uplift_scores[candidate.creative_id]
                    + (1.0 - self.uplift_reward_blend)
                    * reward_scores[candidate.creative_id]
                    for candidate in passed
                }

            constraint_diag: dict[str, dict[str, float]] = {
                candidate.creative_id: {
                    "penalty": 0.0,
                    "violation": 0.0,
                    "feasible": 1.0,
                    "brand_violation": 0.0,
                    "readability_violation": 0.0,
                    "clip_violation": 0.0,
                    "toxicity_violation": 0.0,
                }
                for candidate in passed
            }
            if self.enable_constrained:
                selection_scores, constraint_diag = self.constraint_scorer.adjust_scores(
                    context=context,
                    candidates=passed,
                    base_scores=selection_scores,
                )

            acquisition_bonuses: dict[str, float] = {
                candidate.creative_id: 0.0 for candidate in passed
            }
            if self.enable_active_learning:
                acquisition_bonuses = self.acquisition_strategy.score(
                    context=context,
                    candidates=passed,
                    reward_scores=reward_scores,
                )
                selection_scores = {
                    candidate.creative_id: selection_scores[candidate.creative_id]
                    + self.active_bonus_weight * acquisition_bonuses[candidate.creative_id]
                    for candidate in passed
                }

            ranked = self._select_top_k(
                candidates=passed,
                scores=selection_scores,
                top_k=int(self.cfg.experiment.top_k),
            )
            if not ranked:
                continue

            ranked_reward_scores = {
                candidate.creative_id: reward_scores[candidate.creative_id] for candidate in ranked
            }
            ranked_logged_scores = dict(ranked_reward_scores)
            ranked_selection_scores = {
                candidate.creative_id: selection_scores[candidate.creative_id] for candidate in ranked
            }
            candidate_map = {candidate.creative_id: candidate for candidate in ranked}

            best_true_ctr = max(
                self.simulator.expected_ctr(context=context, product=product, candidate=candidate)
                for candidate in ranked
            )

            if self.real_data_enabled:
                decision = self.policy.select(
                    context=context,
                    candidates=ranked,
                    scores=ranked_selection_scores,
                )
                chosen = candidate_map[decision.creative_id]

                logged_action = int(context.features.get("logged_action", 0.0))
                logged_reward = int(context.features.get("logged_reward", 0.0))
                logged_propensity = float(context.features.get("logged_propensity", 0.5))
                chosen_action = int(chosen.metadata.get("action", 0))

                if bool(self.cfg.data.replay_match_only) and chosen_action != logged_action:
                    self.replay_rows_skipped += 1
                    continue

                target_creative_id = self._logged_target_creative_id(candidate_map, logged_action)
                reward = logged_reward if chosen_action == logged_action else 0
                true_ctr = float(reward)
                best_true_ctr = float(reward)
                group = "treatment" if chosen_action == 1 else "control"
                event_propensity = max(logged_propensity, 1e-3)
                self.replay_rows_used += 1
            else:
                target_creative_id = max(ranked_selection_scores, key=ranked_selection_scores.get)
                group = self._choose_group()
                if group == "treatment":
                    decision = self.policy.select(
                        context=context,
                        candidates=ranked,
                        scores=ranked_selection_scores,
                    )
                else:
                    decision = self.control_policy.select(
                        context=context,
                        candidates=ranked,
                        scores=ranked_selection_scores,
                    )

                chosen = candidate_map[decision.creative_id]
                reward, true_ctr = self.simulator.sample_reward(
                    context=context,
                    product=product,
                    candidate=chosen,
                )
                event_propensity = decision.propensity

            diag = constraint_diag[chosen.creative_id]
            estimated_target_reward = ranked_reward_scores[chosen.creative_id]
            estimated_logged_reward = ranked_logged_scores.get(
                target_creative_id,
                estimated_target_reward,
            )
            chosen_action = float(chosen.metadata.get("action", 0.0))
            logged_action_value = float(
                candidate_map.get(target_creative_id, chosen).metadata.get("action", chosen_action)
            )

            event = ImpressionEvent(
                round_idx=round_idx,
                request_id=context.request_id,
                group=group,
                policy_name=decision.policy_name,
                user_id=context.user_id,
                segment_id=context.segment.segment_id,
                product_id=product.product_id,
                chosen_creative_id=chosen.creative_id,
                target_creative_id=target_creative_id,
                reward=reward,
                propensity=event_propensity,
                predicted_ctr=ranked_reward_scores[chosen.creative_id],
                true_ctr=true_ctr,
                best_true_ctr=best_true_ctr,
                estimated_target_reward=estimated_target_reward,
                estimated_logged_reward=estimated_logged_reward,
                chosen_style=chosen.prompt.style,
                chosen_tone=chosen.prompt.tone,
                selection_score=ranked_selection_scores[chosen.creative_id],
                predicted_uplift=uplift_scores.get(chosen.creative_id, 0.0),
                constraint_penalty=diag["penalty"],
                constraint_violation=diag["violation"],
                acquisition_bonus=self.active_bonus_weight
                * acquisition_bonuses.get(chosen.creative_id, 0.0),
                constraint_feasible=int(diag["feasible"]),
                model_features={
                    "quality": chosen.quality_score,
                    "clip": chosen.clip_similarity,
                    "readability": chosen.readability_score,
                    "brand": chosen.brand_score,
                    "match": chosen.profile_match_score,
                    "attractiveness": product.base_attractiveness,
                    "hour_norm": context.features.get("hour_norm", 0.5),
                    "brand_violation": diag["brand_violation"],
                    "readability_violation": diag["readability_violation"],
                    "clip_violation": diag["clip_violation"],
                    "toxicity_violation": diag["toxicity_violation"],
                    "chosen_action": chosen_action,
                    "logged_action": logged_action_value,
                },
            )
            self.events.append(event)

            self.prompt_model.update([event])
            if bool(self.cfg.experiment.update_reward_model_online):
                self.reward_model.update([event])
            if self.enable_uplift:
                self.uplift_model.update([event])
            if self.enable_constrained:
                self.constraint_scorer.update([event])
            if self.enable_active_learning:
                self.acquisition_strategy.update([event])
            if self.real_data_enabled or group == "treatment":
                self.policy.update(event)

        report = self._build_report()
        self._save_outputs(report)
        return report

    def _load_products(self, cfg: DictConfig) -> list[Product]:
        products: list[Product] = []
        for item in cfg.data.products:
            products.append(
                Product(
                    product_id=str(item.product_id),
                    title=str(item.title),
                    category=str(item.category),
                    image_id=str(item.image_id),
                    base_attractiveness=float(item.base_attractiveness),
                )
            )
        return products

    def _load_segments(self, cfg: DictConfig) -> list[Segment]:
        segments: list[Segment] = []
        for item in cfg.data.segments:
            segments.append(
                Segment(
                    segment_id=str(item.segment_id),
                    style=str(item.style),
                    tone=str(item.tone),
                    palette=tuple(item.palette),
                    ctr_bias=float(item.ctr_bias),
                    quality_bias=float(item.quality_bias),
                )
            )
        return segments

    def _build_context(self, round_idx: int, segment: Segment, product: Product) -> AdContext:
        hour = self.rng.randrange(24)
        user_id = f"user-{self.rng.randrange(self.user_pool_size):05d}"
        request_id = f"req-{round_idx:06d}"

        return AdContext(
            request_id=request_id,
            user_id=user_id,
            placement=self.rng.choice(self.placements),
            device=self.rng.choice(self.devices),
            hour=hour,
            segment=segment,
            features={
                "hour_norm": hour / 23.0,
                "product_attractiveness": product.base_attractiveness,
            },
        )

    def _load_criteo_rows(self, cfg: DictConfig) -> list[dict[str, Any]]:
        dataset_path = Path(str(cfg.data.dataset_path))
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Criteo dataset not found: {dataset_path}. "
                "Download via `python -m novabanner.datasets download criteo_uplift_v2_1 --output-dir data/raw`."
            )

        treatment_col = str(cfg.data.treatment_col)
        target_col = str(cfg.data.target_col)
        propensity_col = str(cfg.data.get("propensity_col", ""))
        fallback_propensity = float(cfg.data.treatment_propensity_fallback)
        feature_columns = [str(col) for col in cfg.data.feature_columns]
        max_rows = int(cfg.data.max_rows)

        rows: list[dict[str, Any]] = []

        open_fn = gzip.open if dataset_path.suffix == ".gz" else open
        with open_fn(dataset_path, mode="rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                if len(rows) >= max_rows:
                    break
                if treatment_col not in row or target_col not in row:
                    continue

                try:
                    treatment = int(float(row[treatment_col]))
                    reward = int(float(row[target_col]))
                except (TypeError, ValueError):
                    continue

                features: list[float] = []
                for col in feature_columns:
                    raw_value = row.get(col, "0")
                    try:
                        features.append(float(raw_value))
                    except (TypeError, ValueError):
                        features.append(0.0)

                if propensity_col and row.get(propensity_col) not in (None, ""):
                    try:
                        propensity = float(row[propensity_col])
                    except (TypeError, ValueError):
                        propensity = fallback_propensity if treatment == 1 else 1.0 - fallback_propensity
                else:
                    propensity = fallback_propensity if treatment == 1 else 1.0 - fallback_propensity
                propensity = max(1e-3, min(1.0 - 1e-3, propensity))

                rows.append(
                    {
                        "row_id": idx,
                        "treatment": treatment,
                        "reward": reward,
                        "propensity": propensity,
                        "features": features,
                    }
                )

        if not rows:
            raise ValueError(
                f"No valid rows parsed from {dataset_path}. "
                f"Expected columns: {treatment_col}, {target_col}."
            )
        return rows

    def _select_product_segment_from_row(
        self,
        replay_row: dict[str, Any],
        round_idx: int,
    ) -> tuple[Product, Segment]:
        product = self.products[round_idx % len(self.products)]
        features = replay_row.get("features", [])
        signal = abs(int((features[0] if features else 0.0) * 1000))
        segment = self.segments[signal % len(self.segments)]
        return product, segment

    def _build_context_from_real_row(
        self,
        round_idx: int,
        replay_row: dict[str, Any],
        segment: Segment,
        product: Product,
    ) -> AdContext:
        hour = round_idx % 24
        request_id = f"req-real-{round_idx:06d}"
        user_id = f"real-user-{replay_row['row_id']:09d}"

        features = {
            "hour_norm": hour / 23.0,
            "product_attractiveness": product.base_attractiveness,
            "logged_action": float(replay_row["treatment"]),
            "logged_reward": float(replay_row["reward"]),
            "logged_propensity": float(replay_row["propensity"]),
        }
        for idx, value in enumerate(replay_row["features"]):
            features[f"criteo_f{idx}"] = value

        return AdContext(
            request_id=request_id,
            user_id=user_id,
            placement=self.placements[round_idx % len(self.placements)],
            device=self.devices[round_idx % len(self.devices)],
            hour=hour,
            segment=segment,
            features=features,
        )

    def _logged_target_creative_id(
        self,
        candidate_map: dict[str, CreativeCandidate],
        logged_action: int,
    ) -> str:
        for creative_id, candidate in candidate_map.items():
            if int(candidate.metadata.get("action", -1)) == logged_action:
                return creative_id
        return next(iter(candidate_map.keys()))

    def _choose_group(self) -> str:
        holdout_ratio = float(self.cfg.experiment.holdout_ratio)
        return "control" if self.rng.random() < holdout_ratio else "treatment"

    def _select_top_k(
        self,
        candidates: list[CreativeCandidate],
        scores: dict[str, float],
        top_k: int,
    ) -> list[CreativeCandidate]:
        ordered = sorted(candidates, key=lambda c: scores[c.creative_id], reverse=True)
        return ordered[:top_k]

    def _build_report(self) -> dict[str, Any]:
        treatment_events = [event for event in self.events if event.group == "treatment"]
        control_events = [event for event in self.events if event.group == "control"]

        counts = {
            "rounds": self.rounds_run,
            "impressions": len(self.events),
            "generated_creatives": self.generated_count,
            "quality_passed_creatives": self.quality_pass_count,
            "quality_pass_rate": (
                self.quality_pass_count / self.generated_count if self.generated_count else 0.0
            ),
        }
        if self.real_data_enabled:
            counts.update(
                {
                    "replay_rows_loaded": len(self.replay_rows),
                    "replay_rows_used": self.replay_rows_used,
                    "replay_rows_skipped": self.replay_rows_skipped,
                    "replay_match_rate": self.replay_rows_used
                    / max(1, self.replay_rows_used + self.replay_rows_skipped),
                }
            )

        bootstrap_samples = int(self.cfg.experiment.get("bootstrap_samples", 200))
        bootstrap_seed = int(self.cfg.experiment.get("bootstrap_seed", int(self.cfg.seed)))

        report = {
            "summary": {
                "counts": counts,
                "feature_flags": {
                    "constrained_optimization": self.enable_constrained,
                    "causal_uplift": self.enable_uplift,
                    "active_learning": self.enable_active_learning,
                },
                "feature_metrics": self._feature_metrics(self.events),
                "overall": self._metrics_for(self.events),
                "treatment": self._metrics_for(treatment_events),
                "control": self._metrics_for(control_events),
                "offline_policy_estimate": {
                    "ips": ips(self.events),
                    "snips": snips(self.events),
                    "dr": doubly_robust(self.events),
                    "target_match_rate": self._target_match_rate(self.events),
                    "ips_bootstrap_interval": bootstrap_metric_interval(
                        self.events,
                        ips,
                        num_bootstrap=bootstrap_samples,
                        seed=bootstrap_seed,
                    ),
                    "snips_bootstrap_interval": bootstrap_metric_interval(
                        self.events,
                        snips,
                        num_bootstrap=bootstrap_samples,
                        seed=bootstrap_seed + 1,
                    ),
                    "dr_bootstrap_interval": bootstrap_metric_interval(
                        self.events,
                        doubly_robust,
                        num_bootstrap=bootstrap_samples,
                        seed=bootstrap_seed + 2,
                    ),
                },
                "uplift": uplift(control_events=control_events, treatment_events=treatment_events),
                "uplift_bootstrap_interval": bootstrap_uplift_interval(
                    control_events=control_events,
                    treatment_events=treatment_events,
                    num_bootstrap=bootstrap_samples,
                    seed=bootstrap_seed + 3,
                ),
            },
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }
        return report

    def _metrics_for(self, events: list[ImpressionEvent]) -> dict[str, Any]:
        if not events:
            return {
                "impressions": 0,
                "clicks": 0,
                "ctr": 0.0,
                "logloss": 0.0,
                "brier": 0.0,
                "auc": None,
                "mean_predicted_ctr": 0.0,
                "mean_true_ctr": 0.0,
                "mean_regret": 0.0,
                "mean_propensity": 0.0,
                "mean_selection_score": 0.0,
                "mean_predicted_uplift": 0.0,
            }

        return {
            "impressions": len(events),
            "clicks": sum(event.reward for event in events),
            "ctr": ctr(events),
            "ctr_wilson_interval": wilson_interval(
                successes=sum(event.reward for event in events),
                trials=len(events),
            ),
            "logloss": logloss(events),
            "brier": brier_score(events),
            "auc": auc_roc(events),
            "mean_predicted_ctr": sum(event.predicted_ctr for event in events) / len(events),
            "mean_true_ctr": sum(event.true_ctr for event in events) / len(events),
            "mean_regret": mean_regret(events),
            "mean_propensity": sum(event.propensity for event in events) / len(events),
            "mean_selection_score": sum(event.selection_score for event in events) / len(events),
            "mean_predicted_uplift": sum(event.predicted_uplift for event in events) / len(events),
        }

    def _feature_metrics(self, events: list[ImpressionEvent]) -> dict[str, float]:
        if not events:
            return {
                "mean_constraint_penalty": 0.0,
                "mean_constraint_violation": 0.0,
                "constraint_feasible_rate": 0.0,
                "mean_acquisition_bonus": 0.0,
            }
        return {
            "mean_constraint_penalty": sum(event.constraint_penalty for event in events)
            / len(events),
            "mean_constraint_violation": sum(event.constraint_violation for event in events)
            / len(events),
            "constraint_feasible_rate": sum(event.constraint_feasible for event in events)
            / len(events),
            "mean_acquisition_bonus": sum(event.acquisition_bonus for event in events)
            / len(events),
        }

    def _target_match_rate(self, events: list[ImpressionEvent]) -> float:
        if not events:
            return 0.0
        matches = sum(
            1 for event in events if event.chosen_creative_id == event.target_creative_id
        )
        return matches / len(events)

    def _save_outputs(self, report: dict[str, Any]) -> None:
        output_dir_value = str(self.cfg.experiment.output_dir)
        if not output_dir_value:
            output_dir_value = str(self.cfg.experiment.output_root)
        output_dir = Path(output_dir_value)
        output_dir.mkdir(parents=True, exist_ok=True)

        report_path = output_dir / str(self.cfg.experiment.report_name)
        logs_path = output_dir / str(self.cfg.experiment.logs_name)

        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        with logs_path.open("w", encoding="utf-8") as f:
            for event in self.events:
                f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
