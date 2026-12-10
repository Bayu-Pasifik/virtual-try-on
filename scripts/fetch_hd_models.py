"""Pre-download the CatVTON HD snapshot weights (~2 GB) into <data>/models/hf.

Usage: .venv/Scripts/python.exe -m scripts.fetch_hd_models
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import paths  # noqa: E402

if __name__ == "__main__":
    paths.init()
    from huggingface_hub import hf_hub_download, snapshot_download

    from app.hd.catvton import ATTN_REPO, ATTN_SUBFOLDER, BASE_REPO, VAE_REPO

    print("attention", hf_hub_download(ATTN_REPO, f"{ATTN_SUBFOLDER}/model.safetensors"), flush=True)
    print("vae", snapshot_download(VAE_REPO, allow_patterns=["config.json", "*.safetensors"]), flush=True)
    print("unet", snapshot_download(BASE_REPO, allow_patterns=["unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
                                                     "scheduler/*", "model_index.json"]),
          flush=True)
    print("done")
