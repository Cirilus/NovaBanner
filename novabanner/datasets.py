from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    slug: str
    name: str
    use_case: str
    supports: tuple[str, ...]
    source_url: str
    download_url: str | None
    notes: str
    hf_repo_id: str | None = None
    load_hint: str | None = None


OPEN_DATASETS: dict[str, DatasetSpec] = {
    "criteo_uplift_v2_1": DatasetSpec(
        slug="criteo_uplift_v2_1",
        name="Criteo Uplift Prediction Dataset v2.1 (unbiased release)",
        use_case="causal uplift modeling for ad treatment vs control",
        supports=("baseline", "causal_uplift"),
        source_url="https://ailab.criteo.com/criteo-uplift-prediction-dataset/",
        download_url="https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",
        notes=(
            "Use the post-erratum unbiased release for treatment/control estimation. "
            "Criteo notes that the first public version had advertiser leakage."
        ),
    ),
    "open_bandit_dataset": DatasetSpec(
        slug="open_bandit_dataset",
        name="Open Bandit Dataset (ZOZO)",
        use_case="off-policy evaluation and bandit learning with logged propensities",
        supports=("baseline", "active_learning", "bandit_ope"),
        source_url="https://research.zozo.com/data_release/data.html",
        download_url="https://research.zozo.com/data_release/open_bandit_dataset.zip",
        notes="Includes random and Bernoulli logging policies for IPS/SNIPS evaluation.",
    ),
    "criteo_banner_filling": DatasetSpec(
        slug="criteo_banner_filling",
        name="Criteo Banner Filling Challenge Dataset",
        use_case="contextual bandit ranking with propensity and click labels",
        supports=("baseline", "constrained_optimization", "bandit_ope"),
        source_url="https://ailab.criteo.com/criteo-banner-filling-challenge/",
        download_url="https://s3-eu-west-1.amazonaws.com/criteo-public/dac/bfc_dataset.zip",
        notes="Large-scale slate/bandit setup with click feedback.",
    ),
    "criteo_click_logs": DatasetSpec(
        slug="criteo_click_logs",
        name="Criteo Click Logs",
        use_case="large-scale CTR prediction for reward model pretraining or benchmarking",
        supports=("baseline", "reward_model", "ctr_prediction"),
        source_url="https://huggingface.co/datasets/criteo/CriteoClickLogs",
        download_url=None,
        notes="Prefer loading from the Hugging Face datasets repo instead of direct archive logic.",
        hf_repo_id="criteo/CriteoClickLogs",
        load_hint="load_dataset('criteo/CriteoClickLogs')",
    ),
    "amazon_berkeley_objects": DatasetSpec(
        slug="amazon_berkeley_objects",
        name="Amazon Berkeley Objects (HF mirror)",
        use_case="proxy product-image dataset for product-preserving banner generation",
        supports=("generation", "grounding", "masking", "visual_proxy"),
        source_url="https://huggingface.co/datasets/amaye15/amazon_berkeley_objects",
        download_url=None,
        notes="Use as a visual proxy dataset because the current repo only stores synthetic image IDs.",
        hf_repo_id="amaye15/amazon_berkeley_objects",
        load_hint="load_dataset('amaye15/amazon_berkeley_objects')",
    ),
    "fashion_products_small": DatasetSpec(
        slug="fashion_products_small",
        name="Fashion Products Small",
        use_case="proxy product-image-plus-text dataset for prompts, similarity, and OCR checks",
        supports=("generation", "quality_scoring", "visual_proxy"),
        source_url="https://huggingface.co/datasets/ceyda/fashion-products-small",
        download_url=None,
        notes="Useful as an image-plus-text proxy before integrating real ad creative assets.",
        hf_repo_id="ceyda/fashion-products-small",
        load_hint="load_dataset('ceyda/fashion-products-small')",
    ),
}


def list_datasets() -> list[dict[str, object]]:
    return [asdict(spec) for spec in OPEN_DATASETS.values()]


def download_dataset(slug: str, output_dir: str | Path) -> Path:
    if slug not in OPEN_DATASETS:
        raise ValueError(f"Unknown dataset slug: {slug}")

    spec = OPEN_DATASETS[slug]
    if not spec.download_url:
        hint = spec.load_hint or "Load from the Hugging Face Hub with `datasets.load_dataset(...)`."
        raise ValueError(
            f"Dataset '{slug}' is registered as a Hugging Face dataset repo, not as a direct archive. "
            f"Source: {spec.source_url}. Hint: {hint}"
        )

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(spec.download_url).name
    destination = destination_dir / filename

    with urllib.request.urlopen(spec.download_url) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)

    return destination


def _main() -> None:
    parser = argparse.ArgumentParser(description="Open dataset helper for NovaBanner experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List dataset options")
    list_parser.add_argument("--json", action="store_true", help="Print JSON output")

    download_parser = subparsers.add_parser("download", help="Download a dataset")
    download_parser.add_argument("slug", help="Dataset slug from `list`")
    download_parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Destination folder for downloaded archives",
    )

    args = parser.parse_args()

    if args.command == "list":
        datasets = list_datasets()
        if args.json:
            print(json.dumps(datasets, ensure_ascii=False, indent=2))
            return
        for item in datasets:
            print(f"- {item['slug']}: {item['name']}")
            print(f"  use_case: {item['use_case']}")
            print(f"  supports: {', '.join(item['supports'])}")
            print(f"  source: {item['source_url']}")
            if item['download_url']:
                print(f"  download: {item['download_url']}")
            if item.get('hf_repo_id'):
                print(f"  hf_repo_id: {item['hf_repo_id']}")
            if item.get('load_hint'):
                print(f"  load_hint: {item['load_hint']}")
            print(f"  notes: {item['notes']}")
        return

    if args.command == "download":
        path = download_dataset(slug=args.slug, output_dir=args.output_dir)
        print(str(path))


if __name__ == "__main__":
    _main()
