"""Populate this checkout's encoder cache; does not train or evaluate a model."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/confirmatory/core.toml"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    os.environ["HF_HOME"] = str(root / "artifacts/huggingface")
    os.environ["HF_HUB_OFFLINE"] = "0"
    from citation_intent.config import load_config
    from huggingface_hub import snapshot_download

    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_config(config_path)
    snapshot_download(
        repo_id=config.model.checkpoint,
        revision="main",
        allow_patterns=["config.json", "vocab.txt", "tokenizer*.json", "tokenizer_config.json", "special_tokens_map.json"],
    )
    if not config.model.weights_revision:
        raise ValueError("The configuration must pin a safetensors weights_revision.")
    snapshot_download(
        repo_id=config.model.checkpoint,
        revision=config.model.weights_revision,
        allow_patterns=["*.safetensors", "*.safetensors.index.json"],
    )
    print(f"Encoder files cached in {root / 'artifacts/huggingface'}")
    print("The offline launchers can now use this cache once the dataset is supplied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
