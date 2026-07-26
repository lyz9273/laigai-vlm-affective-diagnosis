"""Phase 5: Extract InternVL3.5 vision encoder embeddings on LAI-GAI 480.

Mechanistic probe: does the vision encoder carry within-category intensity signal,
or is the deficit already at the visual representation level?

We extract per-image features from the vision encoder (mean-pooled patch tokens
plus CLS) and save as .npy. Downstream ridge regression on these features
(scripts/phase5/ridge_within_category.py) tests whether a linear probe on the
vision encoder recovers within-category intensity ranking that the VLM's own
rating output fails to produce.

Output:
    results/phase5/internvl_embeddings_laigai.npy  (480, D)
    results/phase5/internvl_embeddings_meta.csv    (image_path, sample_id)

Wall clock: ~5-10 min on A100 80GB.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image_tensor(image_path: str, image_size: int = 448) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img)


def load_full_laigai() -> pd.DataFrame:
    """Load the LAI-GAI 480-image subset used in Phase 1 (matches Nowicki).
    The full split contains 847 images; we restrict to the 480 actually rated
    by InternVL3.5 in Phase 1 so the cross-method comparison is like-for-like."""
    splits_dir = Path("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai")
    parts = []
    for s in ("train", "val", "test"):
        p = splits_dir / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)

    # Restrict to the 480-image subset used by Phase 1 InternVL3.5 eval
    phase1_csv = "/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv"
    if Path(phase1_csv).exists():
        keep = set(pd.read_csv(phase1_csv)["image_path"].unique())
        df = df[df["image_path"].isin(keep)].reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    ap.add_argument("--out_dir", default="/scr/user/lyz9273/LAI-GAI-vlm/results/phase5")
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_full_laigai()
    print(f"LAI-GAI images: {len(df)}", flush=True)

    print(f"Loading {args.model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16,
        trust_remote_code=True, low_cpu_mem_usage=False,
    ).cuda().eval()

    # Inspect the vision tower
    vmodel = model.vision_model
    print(f"vision_model type: {type(vmodel).__name__}", flush=True)
    n_layers = len(vmodel.encoder.layers)
    print(f"vision_model num layers: {n_layers}", flush=True)

    embeddings = []
    t0 = time.time()
    with torch.no_grad():
        for i, row in df.iterrows():
            img = load_image_tensor(str(row["image_path"]))  # (3, 448, 448)
            pv = img.unsqueeze(0).cuda().to(torch.bfloat16)  # (1, 3, 448, 448)
            # Vision-only forward. InternViT outputs (B, n_patches+1, hidden)
            # n_patches = (448/14)^2 = 1024 for InternViT-300M (patch_size=14).
            out = vmodel(pixel_values=pv, output_hidden_states=False, return_dict=True)
            # last_hidden_state: (1, n_patches+1, hidden_dim)
            lhs = out.last_hidden_state.float().cpu().numpy()[0]  # (T, D)
            # Two simple representations:
            cls_tok = lhs[0]                           # CLS token embedding
            mean_pool = lhs[1:].mean(axis=0)           # mean of patch tokens
            feat = np.concatenate([cls_tok, mean_pool])  # (2D,)
            embeddings.append(feat)
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  {i+1}/{len(df)} ({el:.1f}s)", flush=True)

    X = np.stack(embeddings).astype(np.float32)
    print(f"Embeddings shape: {X.shape}", flush=True)

    np.save(out_dir / "internvl_embeddings_laigai.npy", X)
    df[["sample_id", "image_path"]].to_csv(out_dir / "internvl_embeddings_meta.csv", index=False)
    print(f"Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
