from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    stage: str
    role: str
    status: str
    rationale: str


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    repo_id: str
    stage: str
    role: str
    status: str
    rationale: str
    load_hint: str


MODEL_CATALOG: dict[str, ModelSpec] = {
    "flux_fill": ModelSpec(
        key="flux_fill",
        repo_id="black-forest-labs/FLUX.1-Fill-dev",
        stage="generation",
        role="primary",
        status="recommended",
        rationale=(
            "Best match for product-preserving banner generation from the current HF stack. "
            "Use for inpainting when the product image must remain the visual anchor."
        ),
    ),
    "clip_l14": ModelSpec(
        key="clip_l14",
        repo_id="openai/clip-vit-large-patch14",
        stage="quality_scoring",
        role="baseline",
        status="recommended",
        rationale=(
            "Strong baseline for image-text similarity. Keep it as the historical baseline "
            "when comparing against newer scoring backbones."
        ),
    ),
    "siglip2_so400m": ModelSpec(
        key="siglip2_so400m",
        repo_id="google/siglip2-so400m-patch14-384",
        stage="quality_scoring",
        role="primary",
        status="recommended",
        rationale=(
            "Modern vision-language scorer to compare against CLIP for prompt-image matching "
            "and product-prompt alignment."
        ),
    ),
    "grounding_dino": ModelSpec(
        key="grounding_dino",
        repo_id="IDEA-Research/grounding-dino-base",
        stage="asset_preservation",
        role="primary",
        status="recommended",
        rationale=(
            "Use for zero-shot product localization before inpainting. It provides the "
            "bounding boxes needed to preserve the product region."
        ),
    ),
    "sam2": ModelSpec(
        key="sam2",
        repo_id="facebook/sam2.1-hiera-base-plus",
        stage="asset_preservation",
        role="primary",
        status="recommended",
        rationale=(
            "Use with Grounding DINO to turn product boxes into masks for inpainting and "
            "for product-integrity checks after generation."
        ),
    ),
    "trocr_printed": ModelSpec(
        key="trocr_printed",
        repo_id="microsoft/trocr-base-printed",
        stage="quality_scoring",
        role="baseline",
        status="recommended",
        rationale=(
            "OCR baseline for banner text readability. Use it to verify CTA legibility and "
            "to detect text artifacts in generated creatives."
        ),
    ),
    "paddleocr_vl": ModelSpec(
        key="paddleocr_vl",
        repo_id="PaddlePaddle/PaddleOCR-VL-1.5",
        stage="quality_scoring",
        role="advanced",
        status="optional",
        rationale=(
            "Heavier OCR and layout parser for richer banner QA, useful when TrOCR is too "
            "limited for mixed text and layout validation."
        ),
    ),
    "nsfw_detector": ModelSpec(
        key="nsfw_detector",
        repo_id="Freepik/nsfw_image_detector",
        stage="safety",
        role="primary",
        status="recommended",
        rationale=(
            "Replace the current synthetic safety proxy with a real image moderation signal. "
            "Use it inside the quality gate before ranking and online traffic."
        ),
    ),
}


DATASET_CATALOG: dict[str, DatasetSpec] = {
    "criteo_uplift": DatasetSpec(
        key="criteo_uplift",
        repo_id="criteo/criteo-uplift",
        stage="learning_to_decide",
        role="primary",
        status="recommended",
        rationale=(
            "Best fit for treatment-vs-control uplift estimation in ads. Keep it as the "
            "default real-world dataset for the causal module."
        ),
        load_hint="load_dataset('criteo/criteo-uplift')",
    ),
    "criteo_click_logs": DatasetSpec(
        key="criteo_click_logs",
        repo_id="criteo/CriteoClickLogs",
        stage="ctr_modeling",
        role="primary",
        status="recommended",
        rationale=(
            "Adds large-scale click logs for CTR prediction, which is more aligned with the "
            "reward model than uplift-only data."
        ),
        load_hint="load_dataset('criteo/CriteoClickLogs')",
    ),
    "criteo_attribution": DatasetSpec(
        key="criteo_attribution",
        repo_id="criteo/criteo-attribution-dataset",
        stage="ctr_modeling",
        role="secondary",
        status="optional",
        rationale=(
            "Useful if the project grows from click optimization toward attribution-aware "
            "reward design."
        ),
        load_hint="load_dataset('criteo/criteo-attribution-dataset')",
    ),
    "amazon_berkeley_objects": DatasetSpec(
        key="amazon_berkeley_objects",
        repo_id="amaye15/amazon_berkeley_objects",
        stage="visual_assets",
        role="proxy",
        status="recommended",
        rationale=(
            "Proxy source of product images for testing product-preserving generation and "
            "masking pipelines."
        ),
        load_hint="load_dataset('amaye15/amazon_berkeley_objects')",
    ),
    "fashion_products_small": DatasetSpec(
        key="fashion_products_small",
        repo_id="ceyda/fashion-products-small",
        stage="visual_assets",
        role="proxy",
        status="recommended",
        rationale=(
            "Proxy image-plus-text dataset for prototyping banner generation, prompt "
            "construction, and similarity scoring."
        ),
        load_hint="load_dataset('ceyda/fashion-products-small')",
    ),
}


def toxicity_risk_explainer() -> str:
    return (
        "toxicity_risk in the current prototype is not a real moderation model output. "
        "It is a synthetic placeholder score stored in candidate metadata and used as a "
        "safety-risk proxy inside the constrained scorer. In a real stack, it should be "
        "replaced with an image safety classifier such as Freepik/nsfw_image_detector or "
        "another moderation backend."
    )


def list_models() -> list[dict[str, str]]:
    return [asdict(spec) for spec in MODEL_CATALOG.values()]


def list_datasets() -> list[dict[str, str]]:
    return [asdict(spec) for spec in DATASET_CATALOG.values()]


def _main() -> None:
    parser = argparse.ArgumentParser(description="Recommended Hugging Face stack for NovaBanner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    models_parser = subparsers.add_parser("list-models", help="List recommended HF models")
    models_parser.add_argument("--json", action="store_true", help="Print JSON output")

    datasets_parser = subparsers.add_parser("list-datasets", help="List recommended HF datasets")
    datasets_parser.add_argument("--json", action="store_true", help="Print JSON output")

    explain_parser = subparsers.add_parser(
        "explain-toxicity-risk",
        help="Explain the meaning of the current toxicity_risk field",
    )
    explain_parser.add_argument("--json", action="store_true", help="Print JSON output")

    args = parser.parse_args()

    if args.command == "list-models":
        items = list_models()
        if args.json:
            print(json.dumps(items, ensure_ascii=False, indent=2))
            return
        for item in items:
            print(f"- {item['key']}: {item['repo_id']}")
            print(f"  stage: {item['stage']}")
            print(f"  role: {item['role']}")
            print(f"  status: {item['status']}")
            print(f"  rationale: {item['rationale']}")
        return

    if args.command == "list-datasets":
        items = list_datasets()
        if args.json:
            print(json.dumps(items, ensure_ascii=False, indent=2))
            return
        for item in items:
            print(f"- {item['key']}: {item['repo_id']}")
            print(f"  stage: {item['stage']}")
            print(f"  role: {item['role']}")
            print(f"  status: {item['status']}")
            print(f"  rationale: {item['rationale']}")
            print(f"  load_hint: {item['load_hint']}")
        return

    if args.command == "explain-toxicity-risk":
        text = toxicity_risk_explainer()
        if args.json:
            print(json.dumps({"toxicity_risk": text}, ensure_ascii=False, indent=2))
            return
        print(text)


if __name__ == "__main__":
    _main()
