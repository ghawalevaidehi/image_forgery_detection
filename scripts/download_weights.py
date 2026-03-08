#!/usr/bin/env python3
"""
Download all DL model weights from HuggingFace Hub into weights/ directory.
Run once before starting the server.

Usage:
    python scripts/download_weights.py              # download all models
    python scripts/download_weights.py --model all  # same
    python scripts/download_weights.py --model general
    python scripts/download_weights.py --model flux
"""

import argparse
from pathlib import Path

MODELS = {
    "general": {
        "repo":      "Ateeqq/ai-vs-human-image-detector",
        "local_dir": Path("weights/ai-vs-human-detector"),
        "files": [
            "config.json",
            "preprocessor_config.json",
            "model.safetensors",
        ],
        "description": "SigLIP2 — general AI vs human (99.2% acc, MJ/SD/DALL-E/GPT-4o)",
    },
    "flux": {
        "repo":      "prithivMLmods/OpenSDI-Flux.1-SigLIP2",
        "local_dir": Path("weights/opensdi-flux"),
        "files": [
            "config.json",
            "preprocessor_config.json",
            "model.safetensors",
        ],
        "description": "SigLIP2 — specialist for Flux.1 diffusion images (91.6% acc)",
    },
}


def download_model(key: str):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub not installed.")
        print("  Run: pip install huggingface-hub")
        raise SystemExit(1)

    cfg = MODELS[key]
    local_dir = cfg["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Model    : {key}")
    print(f"Repo     : {cfg['repo']}")
    print(f"Desc     : {cfg['description']}")
    print(f"Save to  : {local_dir}/")
    print(f"{'='*60}")

    for filename in cfg["files"]:
        dest = local_dir / filename
        if dest.exists():
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"  [skip] {filename} already exists ({size_mb:.1f} MB)")
            continue

        print(f"  ↓ Downloading {filename} ...", end="", flush=True)
        try:
            hf_hub_download(
                repo_id=cfg["repo"],
                filename=filename,
                local_dir=str(local_dir),
            )
            size_mb = (local_dir / filename).stat().st_size / (1024 * 1024)
            print(f" done ({size_mb:.1f} MB)")
        except Exception as e:
            print(f"\n  ERROR: {e}")

    print(f"  ✅ {key} model ready at {local_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Download model weights from HuggingFace Hub."
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="all",
        help="Which model(s) to download (default: all)",
    )
    args = parser.parse_args()

    targets = list(MODELS.keys()) if args.model == "all" else [args.model]

    print(f"Downloading {len(targets)} model(s): {', '.join(targets)}")
    for key in targets:
        download_model(key)

    print("\n✅  All requested weights downloaded.")
    print("    Start the server with: uvicorn app.main:app --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()