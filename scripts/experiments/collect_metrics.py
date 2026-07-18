"""Collect per-run metrics from report.json/events.jsonl into long/wide CSVs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.experiments.derived_metrics import (
    coverage_ratio,
    cumulative_regret,
    diversity_score,
    expected_calibration_error,
    load_events,
    moving_ctr,
    population_stability_index,
    violation_fractions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _safe_get(d: dict | None, *keys: str, default: Any = None) -> Any:
    cur: Any = d if isinstance(d, dict) else {}
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
        if cur is None:
            return default
    return cur


def _flatten_report(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary", {}) or {}
    counts = summary.get("counts", {}) or {}
    overall = summary.get("overall", {}) or {}
    treatment = summary.get("treatment", {}) or {}
    control = summary.get("control", {}) or {}
    feature_metrics = summary.get("feature_metrics", {}) or {}
    offline = summary.get("offline_policy_estimate", {}) or {}
    uplift_ci = summary.get("uplift_bootstrap_interval", {}) or {}

    def lower(d: dict | None) -> float:
        return float(_safe_get(d, "lower", default=float("nan")))

    def upper(d: dict | None) -> float:
        return float(_safe_get(d, "upper", default=float("nan")))

    row = {
        "rounds": counts.get("rounds"),
        "impressions": counts.get("impressions"),
        "generated_creatives": counts.get("generated_creatives"),
        "quality_passed_creatives": counts.get("quality_passed_creatives"),
        "quality_pass_rate": counts.get("quality_pass_rate"),
        "replay_rows_used": counts.get("replay_rows_used"),
        "replay_rows_skipped": counts.get("replay_rows_skipped"),
        "replay_match_rate": counts.get("replay_match_rate"),
        "ctr": overall.get("ctr"),
        "ctr_lower": lower(overall.get("ctr_wilson_interval")),
        "ctr_upper": upper(overall.get("ctr_wilson_interval")),
        "logloss": overall.get("logloss"),
        "brier": overall.get("brier"),
        "auc": overall.get("auc"),
        "mean_predicted_ctr": overall.get("mean_predicted_ctr"),
        "mean_true_ctr": overall.get("mean_true_ctr"),
        "mean_regret": overall.get("mean_regret"),
        "mean_propensity": overall.get("mean_propensity"),
        "mean_selection_score": overall.get("mean_selection_score"),
        "mean_predicted_uplift": overall.get("mean_predicted_uplift"),
        "ctr_treatment": treatment.get("ctr"),
        "ctr_control": control.get("ctr"),
        "regret_treatment": treatment.get("mean_regret"),
        "mean_constraint_penalty": feature_metrics.get("mean_constraint_penalty"),
        "mean_constraint_violation": feature_metrics.get("mean_constraint_violation"),
        "constraint_feasible_rate": feature_metrics.get("constraint_feasible_rate"),
        "mean_acquisition_bonus": feature_metrics.get("mean_acquisition_bonus"),
        "ips": offline.get("ips"),
        "ips_lower": lower(offline.get("ips_bootstrap_interval")),
        "ips_upper": upper(offline.get("ips_bootstrap_interval")),
        "snips": offline.get("snips"),
        "snips_lower": lower(offline.get("snips_bootstrap_interval")),
        "snips_upper": upper(offline.get("snips_bootstrap_interval")),
        "dr": offline.get("dr"),
        "dr_lower": lower(offline.get("dr_bootstrap_interval")),
        "dr_upper": upper(offline.get("dr_bootstrap_interval")),
        "target_match_rate": offline.get("target_match_rate"),
        "uplift": summary.get("uplift"),
        "uplift_lower": lower(uplift_ci),
        "uplift_upper": upper(uplift_ci),
    }
    return row


def _derive_from_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {
            "ece": float("nan"),
            "diversity": float("nan"),
            "coverage": float("nan"),
            "psi": float("nan"),
            "final_cumulative_regret": float("nan"),
            "final_moving_ctr": float("nan"),
            "brand_violation_rate": float("nan"),
            "readability_violation_rate": float("nan"),
            "clip_violation_rate": float("nan"),
            "toxicity_violation_rate": float("nan"),
        }
    cum_regret = cumulative_regret(events)
    mv_ctr = moving_ctr(events, window=200)
    out = {
        "ece": expected_calibration_error(events, num_bins=10),
        "diversity": diversity_score(events),
        "coverage": coverage_ratio(events),
        "psi": population_stability_index(events, num_bins=10),
        "final_cumulative_regret": float(cum_regret[-1]) if cum_regret.size else float("nan"),
        "final_moving_ctr": float(mv_ctr[-1]) if mv_ctr.size else float("nan"),
    }
    out.update(violation_fractions(events))
    return out


def collect(runs_index: Path, output_dir: Path) -> tuple[Path, Path]:
    runs = pd.read_csv(runs_index)
    runs = runs[runs["success"].astype(str).isin({"1", "True", "true"})].copy()

    long_rows: list[dict[str, Any]] = []
    for _, row in runs.iterrows():
        report_path = row.get("report_path", "")
        events_path = row.get("events_path", "")
        if not report_path or not Path(report_path).exists():
            continue

        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        events = load_events(events_path) if events_path else []

        rec = {
            "run_id": row["run_id"],
            "scenario": row["scenario"],
            "group": row["group"],
            "seed": int(row["seed"]),
            "num_rounds": int(row["num_rounds"]),
            "flag_a": int(row["flag_a"]),
            "flag_b": int(row["flag_b"]),
            "flag_c": int(row["flag_c"]),
            "elapsed_sec": float(row["elapsed_sec"]),
            "peak_memory_kb": float(row["peak_memory_kb"]),
            "commit": row.get("commit", ""),
        }
        rec.update(_flatten_report(report))
        rec.update(_derive_from_events(events))
        long_rows.append(rec)

    long_df = pd.DataFrame(long_rows)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_path = output_dir / "metrics_long.csv"
    long_df.to_csv(long_path, index=False)

    if long_df.empty:
        wide_df = long_df.copy()
    else:
        numeric_cols = long_df.select_dtypes(include=[np.number]).columns.tolist()
        for k in {"seed", "num_rounds", "flag_a", "flag_b", "flag_c"}:
            if k in numeric_cols:
                numeric_cols.remove(k)
        grouped = long_df.groupby(["group", "scenario"], dropna=False)
        agg = grouped[numeric_cols].agg(["mean", "std", "count"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        wide_df = agg.reset_index()
        flag_table = long_df.groupby(["group", "scenario"], dropna=False)[
            ["flag_a", "flag_b", "flag_c"]
        ].first().reset_index()
        wide_df = wide_df.merge(flag_table, on=["group", "scenario"], how="left")
    wide_path = output_dir / "metrics_wide.csv"
    wide_df.to_csv(wide_path, index=False)
    return long_path, wide_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect per-run metrics")
    parser.add_argument("--runs-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    long_path, wide_path = collect(args.runs_index, args.output_dir)
    print(f"metrics_long.csv: {long_path}")
    print(f"metrics_wide.csv: {wide_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
