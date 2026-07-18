from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "benchmarks"


@dataclass(frozen=True)
class RunSpec:
    scenario: str
    group: str
    overrides: tuple[str, ...]
    requires_criteo: bool = False
    flags: dict[str, bool] = field(default_factory=dict)


def _flag_overrides(flag_a: bool, flag_b: bool, flag_c: bool) -> list[str]:
    overrides: list[str] = []
    overrides.append(f"features.constrained_optimization.enabled={'true' if flag_a else 'false'}")
    if flag_a:
        overrides.append("constrained_scorer=lagrangian")
    overrides.append(f"features.causal_uplift.enabled={'true' if flag_b else 'false'}")
    if flag_b:
        overrides.append("uplift_model=dr_linear")
    overrides.append(f"features.active_learning.enabled={'true' if flag_c else 'false'}")
    if flag_c:
        overrides.append("acquisition=uncertainty_diversity")
    return overrides


def _ablation_specs() -> list[RunSpec]:
    matrix = [
        ("S0", False, False, False),
        ("SA", True, False, False),
        ("SB", False, True, False),
        ("SC", False, False, True),
        ("SAB", True, True, False),
        ("SAC", True, False, True),
        ("SBC", False, True, True),
        ("SABC", True, True, True),
    ]
    specs: list[RunSpec] = []
    for scenario, a, b, c in matrix:
        specs.append(
            RunSpec(
                scenario=scenario,
                group="ablation",
                overrides=tuple(_flag_overrides(a, b, c)),
                flags={"A": a, "B": b, "C": c},
            )
        )
    return specs


def _criteo_specs() -> list[RunSpec]:
    flag_groups = [("R0", False, False, False), ("RABC", True, True, True)]
    specs: list[RunSpec] = []
    for scenario, a, b, c in flag_groups:
        base = ["data=criteo_uplift_replay", "generator=criteo_action"]
        base.extend(_flag_overrides(a, b, c))
        specs.append(
            RunSpec(
                scenario=scenario,
                group="criteo",
                overrides=tuple(base),
                requires_criteo=True,
                flags={"A": a, "B": b, "C": c},
            )
        )
    return specs


def _sensitivity_specs() -> list[RunSpec]:
    base_overrides = tuple(_flag_overrides(True, True, True))
    specs: list[RunSpec] = []

    def make(prefix: str, key: str, values: Sequence[float | int]) -> None:
        for value in values:
            value_str = str(value)
            scenario = f"{prefix}_{value_str.replace('.', 'p')}"
            overrides = list(base_overrides) + [f"{key}={value_str}"]
            specs.append(
                RunSpec(
                    scenario=scenario,
                    group=prefix,
                    overrides=tuple(overrides),
                    flags={"A": True, "B": True, "C": True, key: value},
                )
            )

    make("holdout", "experiment.holdout_ratio", [0.05, 0.10, 0.15, 0.20, 0.30])
    make("blend", "features.causal_uplift.reward_blend", [0.0, 0.1, 0.3, 0.5, 0.7, 1.0])
    make("bonus", "features.active_learning.bonus_weight", [0.0, 0.1, 0.25, 0.5, 1.0])
    make("topk", "experiment.top_k", [1, 3, 5, 10])
    return specs


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        return ""
    return out


def _run_one(
    spec: RunSpec,
    seed: int,
    num_rounds: int,
    output_root: Path,
    bootstrap_samples: int,
) -> dict[str, str]:
    run_id = f"{spec.group}_{spec.scenario}_s{seed}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # novabanner.main rewrites experiment.output_dir from output_root + date/time,
    # so route everything via output_root and glob the resulting directory after.
    overrides = list(spec.overrides) + [
        f"seed={seed}",
        f"experiment.num_rounds={num_rounds}",
        f"experiment.bootstrap_samples={bootstrap_samples}",
        f"experiment.bootstrap_seed={seed}",
        f"experiment.output_root={run_dir.as_posix()}",
    ]
    cmd = ["uv", "run", "python", "-m", "novabanner.main"] + overrides

    tracemalloc.start()
    started = time.perf_counter()
    completed = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    success = completed.returncode == 0

    candidates = sorted(run_dir.rglob("report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    report_path = candidates[0] if candidates else None
    events_path: Path | None = None
    if report_path is not None:
        candidate_events = report_path.parent / "events.jsonl"
        if candidate_events.exists():
            events_path = candidate_events

    log_path = run_dir / "run_log.txt"
    log_path.write_text(
        (completed.stdout or "") + "\n--- STDERR ---\n" + (completed.stderr or ""),
        encoding="utf-8",
    )

    return {
        "run_id": run_id,
        "scenario": spec.scenario,
        "group": spec.group,
        "seed": seed,
        "num_rounds": num_rounds,
        "report_path": str(report_path) if report_path else "",
        "events_path": str(events_path) if events_path else "",
        "elapsed_sec": f"{elapsed:.3f}",
        "peak_memory_kb": f"{peak_mem / 1024:.1f}",
        "success": "1" if success and report_path else "0",
        "commit": _git_commit(),
        "overrides": " ".join(spec.overrides),
        "flag_a": "1" if spec.flags.get("A") else "0",
        "flag_b": "1" if spec.flags.get("B") else "0",
        "flag_c": "1" if spec.flags.get("C") else "0",
        "timestamp": datetime.now(tz=__import__("datetime").timezone.utc).isoformat(timespec="seconds"),
    }


def _build_specs(skip_criteo: bool, skip_sensitivity: bool) -> list[RunSpec]:
    specs = _ablation_specs()
    if not skip_criteo:
        specs.extend(_criteo_specs())
    if not skip_sensitivity:
        specs.extend(_sensitivity_specs())
    return specs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the experiment matrix")
    parser.add_argument("--num-rounds", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--sensitivity-seeds", type=int, nargs="+", default=None,
                        help="Seeds for sensitivity sweeps (defaults to first --seeds value)")
    parser.add_argument("--bootstrap-samples", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--skip-criteo", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--only", type=str, nargs="+", default=None,
                        help="Restrict to specific scenarios (e.g. S0 SABC)")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = _build_specs(skip_criteo=args.skip_criteo, skip_sensitivity=args.skip_sensitivity)
    if args.only:
        keep = set(args.only)
        specs = [s for s in specs if s.scenario in keep]

    sensitivity_seeds = args.sensitivity_seeds or [args.seeds[0]]

    index_path = args.output_dir / "runs_index.csv"
    fieldnames = [
        "run_id", "scenario", "group", "seed", "num_rounds",
        "report_path", "events_path", "elapsed_sec", "peak_memory_kb",
        "success", "commit", "overrides", "flag_a", "flag_b", "flag_c",
        "timestamp",
    ]
    with index_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        total = sum(
            len(args.seeds) if spec.group in {"ablation", "criteo"} else len(sensitivity_seeds)
            for spec in specs
        )
        idx = 0
        for spec in specs:
            seeds = args.seeds if spec.group in {"ablation", "criteo"} else sensitivity_seeds
            for seed in seeds:
                idx += 1
                print(f"[{idx}/{total}] {spec.group}/{spec.scenario} seed={seed}", flush=True)
                row = _run_one(
                    spec=spec,
                    seed=seed,
                    num_rounds=args.num_rounds,
                    output_root=args.output_dir,
                    bootstrap_samples=args.bootstrap_samples,
                )
                writer.writerow(row)
                fh.flush()
                print(
                    f"   ok={row['success']} time={row['elapsed_sec']}s "
                    f"-> {row['report_path']}",
                    flush=True,
                )

    print(f"\nDone. Index: {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
