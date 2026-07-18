from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any

from hydra import compose, initialize
from hydra.utils import instantiate
from omegaconf import DictConfig, open_dict

from novabanner.pipeline import BannerExperimentPipeline


def main() -> None:
    multirun, cli_overrides = _parse_cli(sys.argv[1:])

    with initialize(version_base=None, config_path="../conf", job_name="novabanner"):
        if multirun:
            override_sets = _expand_multirun_overrides(cli_overrides)
            _run_multirun(override_sets)
        else:
            cfg = compose(config_name="config", overrides=cli_overrides)
            run_dir = _single_run_dir(cfg)
            summary = _run_single(cfg=cfg, output_dir=run_dir)
            print(json.dumps(summary, ensure_ascii=False, indent=2))


def _run_multirun(override_sets: list[list[str]]) -> None:
    base_cfg = compose(config_name="config")
    now = datetime.now()
    root = (
        Path(str(base_cfg.experiment.multirun_root))
        / now.strftime("%Y-%m-%d")
        / now.strftime("%H-%M-%S")
    )
    root.mkdir(parents=True, exist_ok=True)

    aggregate: list[dict[str, Any]] = []
    for idx, overrides in enumerate(override_sets):
        cfg = compose(config_name="config", overrides=overrides)
        run_tag = _override_tag(overrides) or f"run-{idx:03d}"
        run_dir = root / f"{idx:03d}_{run_tag}"
        summary = _run_single(cfg=cfg, output_dir=run_dir)

        aggregate.append(
            {
                "run_index": idx,
                "overrides": overrides,
                "output_dir": str(run_dir),
                "summary": summary,
            }
        )
        print(
            json.dumps(
                {
                    "run_index": idx,
                    "overrides": overrides,
                    "ctr": summary["overall"]["ctr"],
                    "uplift": summary["uplift"],
                    "output_dir": str(run_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    summary_path = root / "multirun_summary.json"
    summary_path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_single(cfg: DictConfig, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open_dict(cfg):
        cfg.experiment.output_dir = str(output_dir)

    pipeline = BannerExperimentPipeline(
        cfg=cfg,
        profiler=instantiate(cfg.profiler),
        prompt_model=instantiate(cfg.prompt_model),
        generator=instantiate(cfg.generator),
        quality_filter=instantiate(cfg.quality_filter),
        reward_model=instantiate(cfg.reward_model),
        policy=instantiate(cfg.policy),
        simulator=instantiate(cfg.simulator),
        constraint_scorer=instantiate(cfg.constrained_scorer),
        uplift_model=instantiate(cfg.uplift_model),
        acquisition_strategy=instantiate(cfg.acquisition),
    )
    report = pipeline.run()
    return dict(report["summary"])


def _single_run_dir(cfg: DictConfig) -> Path:
    now = datetime.now()
    return (
        Path(str(cfg.experiment.output_root))
        / now.strftime("%Y-%m-%d")
        / now.strftime("%H-%M-%S")
    )


def _parse_cli(args: list[str]) -> tuple[bool, list[str]]:
    multirun = False
    overrides: list[str] = []
    for token in args:
        if token in {"--multirun", "-m"}:
            multirun = True
            continue
        overrides.append(token)
    return multirun, overrides


def _expand_multirun_overrides(overrides: list[str]) -> list[list[str]]:
    static: list[str] = []
    sweep_pairs: list[tuple[str, list[str]]] = []

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected key=value")
        key, value = item.split("=", 1)
        if "," in value and not value.startswith("["):
            sweep_pairs.append((key, [candidate.strip() for candidate in value.split(",")]))
        else:
            static.append(item)

    if not sweep_pairs:
        return [static]

    expanded: list[list[str]] = []
    keys = [key for key, _ in sweep_pairs]
    values_list = [values for _, values in sweep_pairs]
    for values in product(*values_list):
        run_overrides = list(static)
        for key, value in zip(keys, values):
            run_overrides.append(f"{key}={value}")
        expanded.append(run_overrides)

    return expanded


def _override_tag(overrides: list[str]) -> str:
    if not overrides:
        return "default"
    token = "__".join(overrides)
    token = re.sub(r"[^a-zA-Z0-9._=-]+", "_", token)
    return token[:120]


if __name__ == "__main__":
    main()
