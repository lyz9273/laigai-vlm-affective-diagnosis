"""
Phase 1.3 v2: Prompt-paraphrase-based epistemic uncertainty.

Phase 1.3 found that temperature-sampling uncertainty is unreliable
(std=0 in 52% of cases, rho vs error often negative). Hypothesis:
paraphrase-based MC — varying the user prompt wording with semantically
equivalent rewrites — captures epistemic uncertainty better than thermal
sampling of a fixed prompt.

Design:
  - 5 semantically equivalent paraphrases per dim (hand-written)
  - For each (image, dim): query each paraphrase once, greedy decode
    (temperature=0), take mean and std across the 5 paraphrase-responses
  - Compare to Phase 1.1 temperature uncertainty on:
    * frac(std=0), mean std
    * Spearman rho(std, abs_error) — hopefully positive now
    * Selective prediction MAE curves

Inputs: LAI-GAI 200-img subset (seed=42), 6 dims, 5 paraphrases × 1 sample each
Runtime: 200 × 6 × 5 = 6000 queries ≈ 3-4 h
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SCALE = 7

DIM_DEFINITIONS = {
    "positive": "Feelings of pleasure, satisfaction, or well-being, often associated with favorable situations.",
    "negative": "Feelings of discomfort, displeasure, or distress, often associated with unfavorable situations.",
    "calm": "A sense of tranquility and composure, with low levels of emotional arousal or agitation.",
    "aroused": "Heightened physiological and psychological activity, such as increased heart rate, energy, or alertness.",
    "motivated to approach": "An emotional drive to pursue a desired goal, object, or situation, often associated with curiosity, attraction, or reward.",
    "motivated to avoid": "An emotional drive to move away from an undesired or threatening goal, object, or situation, often associated with fear, discomfort, or aversion.",
}

GT_COL_MAP = {
    "positive": "positive_mean", "negative": "negative_mean",
    "calm": "calm_mean", "aroused": "aroused_mean",
    "motivated to approach": "approach_mean", "motivated to avoid": "avoid_mean",
}

SYSTEM_MSG = (
    "You are an affective scientist tasked with rating images on specific affective dimensions.\n"
    f"Use a scale from 1 (very low) to {SCALE} (very high). "
    "Respond with only the single numerical rating."
)

# 5 semantically equivalent paraphrases (P1 = Nowicki original)
PARAPHRASES = [
    # P1: Nowicki-style
    "Please rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
    "Definition: {emotion_name} is {definition}\n"
    "Provide only the single numerical rating (1-{scale}).",
    # P2: imperative
    "Rate the amount of **{emotion_name}** this image would elicit in a typical viewer. "
    "Use the {scale}-point scale where 1 means very low and {scale} means very high. "
    "{emotion_name} refers to: {definition} Output only the number.",
    # P3: question form
    "On a scale from 1 to {scale}, how much **{emotion_name}** would the average person feel when viewing this image? "
    "For context, {emotion_name} is defined as: {definition} Answer with a single integer only.",
    # P4: observational
    "Consider how an average viewer would respond to this image. Estimate their level of **{emotion_name}** "
    "(where {emotion_name} = {definition}) on a {scale}-point scale from 1 (very low) to {scale} (very high). "
    "Respond with just the number.",
    # P5: evaluative
    "Assess this image's capacity to evoke **{emotion_name}** in an average person. "
    "{emotion_name}: {definition} Give your assessment as a single integer from 1 to {scale}.",
]


def load_image_tensor(path, size=448):
    t = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t(Image.open(path).convert("RGB")).unsqueeze(0).to(torch.float16).cuda()


def parse_num(resp, scale):
    m = re.search(r'\b([1-9])\b', resp)
    if m:
        v = int(m.group(1))
        if 1 <= v <= scale:
            return v
    m = re.search(r'\d+', resp)
    if m:
        v = int(m.group())
        if 1 <= v <= scale:
            return v
    return None


def load_laigai(subsample=200, seed=42):
    splits_dir = Path("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai")
    parts = []
    for s in ("train", "val", "test"):
        p = splits_dir / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)
    if subsample > 0 and subsample < len(df):
        df = df.sample(n=subsample, random_state=seed).reset_index(drop=True)
    return df


def main(args):
    print(f"Loading {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModel.from_pretrained(
        args.model_id, torch_dtype=torch.float16,
        trust_remote_code=True, low_cpu_mem_usage=False,
    ).cuda().eval()
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.system_message = SYSTEM_MSG

    df = load_laigai(args.subsample, args.subsample_seed)
    print(f"LAI-GAI: {len(df)} images")

    gen_cfg = dict(max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, row in df.iterrows():
        if i % 20 == 0:
            print(f"  [{i}/{len(df)}]")
        pv = load_image_tensor(str(row["image_path"]))
        for dim_name, defn in DIM_DEFINITIONS.items():
            gt_col = GT_COL_MAP[dim_name]
            if pd.isna(row[gt_col]):
                continue
            vals = []
            for pi, tmpl in enumerate(PARAPHRASES):
                q = tmpl.format(emotion_name=dim_name, definition=defn, scale=SCALE)
                try:
                    resp = model.chat(tokenizer=tokenizer, pixel_values=pv,
                                      question=q, generation_config=gen_cfg)
                except Exception:
                    resp = ""
                v = parse_num(resp, SCALE)
                if v is not None:
                    vals.append(float(v))
            if not vals:
                continue
            rows.append({
                "image_path": row["image_path"],
                "dataset": "laigai",
                "dim_name": dim_name,
                "gt": float(row[gt_col]),
                "pred_mean": statistics.mean(vals),
                "pred_std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                "pred_n_valid": len(vals),
                "pred_samples": json.dumps(vals),
            })

    df_out = pd.DataFrame(rows)
    df_out["signed_error"] = df_out["pred_mean"] - df_out["gt"]
    df_out["abs_error"] = df_out["signed_error"].abs()
    df_out.to_csv(out / "predictions.csv", index=False)
    print(f"Saved {len(df_out)} predictions to {out}")

    # Compare to temperature uncertainty
    print("\n" + "=" * 70)
    print("PARAPHRASE UNCERTAINTY vs TEMPERATURE UNCERTAINTY")
    print("=" * 70)
    print(f"Paraphrase frac(std=0): {(df_out['pred_std'] == 0).mean():.2%}")
    print(f"Paraphrase mean std:    {df_out['pred_std'].mean():.4f}")
    for dim, g in df_out.groupby("dim_name"):
        if len(g) < 20 or g["pred_std"].std() == 0:
            continue
        rho, p = spearmanr(g["pred_std"].values, g["abs_error"].values)
        r_r, _ = pearsonr(g["gt"].values, g["pred_mean"].values) if len(g) > 2 else (float("nan"), 1)
        print(f"  {dim:22s}: ρ(std,|err|)={rho:+.4f} (p={p:.4f}) r={r_r:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="results/phase1/paraphrase_uncertainty")
    p.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    p.add_argument("--subsample", type=int, default=200)
    p.add_argument("--subsample_seed", type=int, default=42)
    args = p.parse_args()
    main(args)
