"""Phase 4: Second-VLM validation — replicate the core diagnosis on Qwen2-VL-7B.

Reviewer R3 / R5 both said: "the one thing that would move this from Weak Accept
to clean Accept is replicating the core diagnosis (overall r vs within-category r,
cat-mean decomposition) on one second VLM."

This script runs the minimum necessary to answer that: Qwen2-VL-7B zero-shot on
LAI-GAI 480 images, 6 dimensions, n=5 samples per query, T=0.5. Saves per-image
predictions for downstream decomposition (cat-mean vs ctx-iso) analysis.

Expected wall clock: ~3-4 hours on A100 80GB.

NOT submitted at prep time (tick #26). To submit:
    cd /scr/user/lyz9273/LAI-GAI-vlm
    sbatch scripts/phase4/slurm_qwen2vl_diagnosis.sh

After it finishes:
    python scripts/phase4/decompose_second_vlm.py

If the within-category collapse and cat-mean pattern reproduce on Qwen2-VL, the
paper moves from "one model has this pathology" to "property of current open VLMs"
and is Accept-level.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# Reuse the Nowicki protocol exactly
SYSTEM_TEMPLATE = (
    "You are an affective scientist tasked with rating images on specific affective dimensions.\n"
    "Your goal is to rate how much the specified emotion or affective dimension the provided picture would elicit in an average person.\n"
    "Use a scale from 1 (very low) to {scale} (very high) for the rating.\n"
    "Base your rating on the definition provided in the user prompt. Be precise in your rating, don't use fixed parameters or heuristics, focus on nuanced assessment.\n"
    "Output Format: VERY IMPORTANT - Respond ONLY with the single numerical rating (1-{scale}) for the dimension requested in the user prompt. Do NOT include the name of the dimension, any explanations, apologies, introductions, or any other text. Just one number."
)

USER_TEMPLATE = (
    "Please rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
    "Definition: {emotion_name} is {definition}\n"
    "Provide only the single numerical rating (1-{scale})."
)

LAIGAI_DIMS = {
    "positive": ("positive_mean", "Feelings of pleasure, satisfaction, or well-being, often associated with favorable situations."),
    "negative": ("negative_mean", "Feelings of discomfort, displeasure, or distress, often associated with unfavorable situations."),
    "calm": ("calm_mean", "A sense of tranquility and composure, with low levels of emotional arousal or agitation."),
    "aroused": ("aroused_mean", "Heightened physiological and psychological activity, such as increased heart rate, energy, or alertness."),
    "motivated to approach": ("approach_mean", "An emotional drive to pursue a desired goal, object, or situation, often associated with curiosity, attraction, or reward."),
    "motivated to avoid": ("avoid_mean", "An emotional drive to move away from an undesired or threatening goal, object, or situation, often associated with fear, discomfort, or aversion."),
}

IAPS_DIMS = {
    "emotional valence": ("valence_raw", "The degree of pleasantness or unpleasantness of an emotional experience, ranging from very negative to very positive."),
    "emotional arousal": ("arousal_raw", "The degree of physiological activation or intensity of the emotional response, ranging from very calm to very excited."),
}

NAPS_DIMS = {
    "emotional valence": ("valence_raw", "The degree of pleasantness or unpleasantness of an emotional experience, ranging from very negative to very positive."),
    "emotional arousal": ("arousal_raw", "The degree of physiological activation or intensity of the emotional response, ranging from very calm to very excited."),
}

DATASET_CONFIG = {
    "laigai": {"dims": LAIGAI_DIMS, "scale": 7},
    "iaps": {"dims": IAPS_DIMS, "scale": 9},
    "naps": {"dims": NAPS_DIMS, "scale": 7},
}


def parse_rating(text, scale):
    import re
    m = re.search(r'\b([1-9]|10)\b', text)
    if not m:
        return None
    v = int(m.group(1))
    return v if 1 <= v <= scale else None


def parse_dataset_df(splits_dir, dataset_name):
    parts = []
    for s in ("train", "val", "test"):
        p = Path(splits_dir) / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts).drop_duplicates("image_path").reset_index(drop=True)
    df = df[df["dataset_name"] == dataset_name].reset_index(drop=True)
    return df


def build_messages(image_path, dim_name, definition, scale):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_TEMPLATE.format(scale=scale)}]},
        {"role": "user", "content": [
            {"type": "image", "image": f"file://{image_path}"},
            {"type": "text", "text": USER_TEMPLATE.format(emotion_name=dim_name, definition=definition, scale=scale)},
        ]},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    ap.add_argument("--dataset", default="laigai", choices=["laigai", "iaps", "naps"])
    ap.add_argument("--splits_dir", default=None,
                    help="Defaults to /scr/.../data/splits/<dataset>")
    ap.add_argument("--out", default=None,
                    help="Defaults to /scr/.../results/phase4/qwen2vl_<dataset>")
    ap.add_argument("--n_samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--manifest", type=str, default=None,
                    help="CSV with image_path column; overrides phase1 auto-match when set.")
    ap.add_argument("--gen_seed", type=int, default=42,
                    help="Seed for python/numpy/torch controlling VLM sampling.")
    args = ap.parse_args()

    # Explicit seeds for reproducibility (temperature sampling still stochastic).
    import random as _random
    _random.seed(args.gen_seed)
    np.random.seed(args.gen_seed)
    torch.manual_seed(args.gen_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.gen_seed)
    print(f"[seed] gen_seed={args.gen_seed} applied to python/numpy/torch")

    cfg = DATASET_CONFIG[args.dataset]
    dims = cfg["dims"]
    scale = cfg["scale"]

    splits_dir = args.splits_dir or f"/scr/user/lyz9273/LAI-GAI-vlm/data/splits/{args.dataset}"
    out_path = args.out or f"/scr/user/lyz9273/LAI-GAI-vlm/results/phase4/qwen2vl_{args.dataset}"
    out = Path(out_path)
    out.mkdir(parents=True, exist_ok=True)

    df = parse_dataset_df(splits_dir, args.dataset)

    if args.manifest and os.path.exists(args.manifest):
        keep = set(pd.read_csv(args.manifest)["image_path"].astype(str).unique())
        before = len(df)
        df = df[df["image_path"].astype(str).isin(keep)].reset_index(drop=True)
        print(f"[manifest] filtered {before} → {len(df)} (manifest={args.manifest})")
    else:
        # Restrict to the exact image subset used by Phase 1 InternVL3.5 eval so
        # the cross-VLM comparison is like-for-like.
        phase1_map = {
            "laigai": "/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv",
            "iaps":   "/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/iaps_zs/predictions.csv",
            "naps":   "/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/naps_zs/predictions.csv",
        }
        phase1_csv = phase1_map.get(args.dataset)
        if phase1_csv and os.path.exists(phase1_csv):
            keep = set(pd.read_csv(phase1_csv)["image_path"].unique())
            df = df[df["image_path"].isin(keep)].reset_index(drop=True)
    print(f"Loaded {len(df)} {args.dataset} images (scale 1-{scale}, dims={list(dims.keys())})")

    # Load Qwen2-VL
    print(f"Loading {args.model}...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model.eval()

    rows = []
    t_start = time.time()
    for i, row in df.iterrows():
        image_path = row["image_path"]
        if not os.path.exists(image_path):
            continue
        for dim_name, (gt_col, definition) in dims.items():
            if gt_col not in row or pd.isna(row[gt_col]):
                continue
            gt = row[gt_col]
            messages = build_messages(image_path, dim_name, definition, scale)
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            # n_samples outputs at temperature
            samples = []
            for k in range(args.n_samples):
                with torch.no_grad():
                    out_ids = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=args.temperature,
                        max_new_tokens=10,
                    )
                generated_ids = [out_ids[0][len(inputs["input_ids"][0]):]]
                text_out = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                r = parse_rating(text_out, scale)
                if r is not None:
                    samples.append(r)

            if samples:
                pred_mean = float(np.mean(samples))
                pred_std = float(np.std(samples))
                rows.append({
                    "image_path": image_path,
                    "dim_name": dim_name,
                    "gt": float(gt),
                    "pred_mean": pred_mean,
                    "pred_std": pred_std,
                    "pred_n_valid": len(samples),
                    "signed_error": pred_mean - float(gt),
                    "abs_error": abs(pred_mean - float(gt)),
                })
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (len(df) - i - 1)
            print(f"  [{i+1}/{len(df)}] elapsed={elapsed:.0f}s eta={eta:.0f}s")

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(out / "predictions.csv", index=False)
    print(f"\nSaved {len(pred_df)} predictions to {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
