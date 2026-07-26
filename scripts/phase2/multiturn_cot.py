"""
Phase 2.2 v2: Multi-turn CoT.

Stronger context forcing than Phase 2.2 single-turn JSON: use two-turn
conversation. Turn 1 asks the model to describe scene, subjects, and
affective cues. Turn 2 asks for the numerical rating, referencing the
model's own Turn 1 response.

Hypothesis: by committing to a scene description before being asked for
a rating, the model is forced to condition on concrete visual evidence
rather than a category prototype. Should further improve within-category
r beyond Phase 2.2 single-turn JSON.

Inputs: 200 LAI-GAI images (seed=42), 6 dims, n=3 samples
Cost: 200 × 6 × 3 × 2 turns = 7200 model.chat calls ≈ 6-8h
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
from scipy.stats import pearsonr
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
    "You are an affective scientist analyzing images for their emotional content. "
    "Provide detailed and careful observations before giving numerical ratings."
)

TURN1 = (
    "Describe this image focusing on three things: (1) the main scene and subjects, "
    "(2) specific visual elements that are affectively relevant "
    "(facial expressions, postures, objects, settings, actions), "
    "(3) what emotional response an average viewer might have. "
    "Keep your response to 3-4 sentences."
)

TURN2 = (
    "Based on your analysis above, rate how much **{emotion_name}** this image would elicit "
    "in an average person on a scale of 1-{scale}. "
    "{emotion_name} means: {definition}\n"
    "Respond with ONLY the single integer rating (1-{scale}). No explanation."
)


def load_image_tensor(path, size=448):
    t = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t(Image.open(path).convert("RGB")).unsqueeze(0).to(torch.float16).cuda()


def parse_num(resp, scale):
    # Take last integer in the response (after reasoning text)
    nums = re.findall(r'\b(\d+)\b', resp)
    for n in reversed(nums):
        v = int(n)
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

    gen_cfg_turn1 = dict(max_new_tokens=200, do_sample=True, temperature=0.5,
                         pad_token_id=tokenizer.eos_token_id)
    gen_cfg_turn2 = dict(max_new_tokens=30, do_sample=True, temperature=0.5,
                         pad_token_id=tokenizer.eos_token_id)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    descriptions_log = []

    for i, row in df.iterrows():
        if i % 20 == 0:
            print(f"  [{i}/{len(df)}]")
        pv = load_image_tensor(str(row["image_path"]))

        # Turn 1: scene description (once per image, reused across dims)
        # Use n=1 to save compute; description is shared across the 6 dims
        try:
            description, history = model.chat(
                tokenizer=tokenizer, pixel_values=pv, question=TURN1,
                generation_config=gen_cfg_turn1, history=None, return_history=True,
            )
        except Exception as e:
            print(f"    turn1 failed: {e}")
            continue

        descriptions_log.append({"image_path": row["image_path"], "description": description[:500]})

        for dim_name, defn in DIM_DEFINITIONS.items():
            gt_col = GT_COL_MAP[dim_name]
            if pd.isna(row[gt_col]):
                continue
            q2 = TURN2.format(emotion_name=dim_name, definition=defn, scale=SCALE)
            vals = []
            for _ in range(args.n_samples):
                try:
                    resp2, _ = model.chat(
                        tokenizer=tokenizer, pixel_values=pv, question=q2,
                        generation_config=gen_cfg_turn2, history=history, return_history=True,
                    )
                except Exception:
                    resp2 = ""
                v = parse_num(resp2, SCALE)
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
    pd.DataFrame(descriptions_log).to_csv(out / "descriptions.csv", index=False)
    print(f"Saved {len(df_out)} predictions to {out}")

    print("\n" + "=" * 70)
    print("MULTI-TURN COT SUMMARY")
    print("=" * 70)
    for dim_name in DIM_DEFINITIONS:
        g = df_out[df_out["dim_name"] == dim_name]
        if len(g) < 10:
            continue
        gt, pr = g["gt"].values, g["pred_mean"].values
        r = float(pearsonr(gt, pr)[0])
        mae = float(np.mean(np.abs(pr - gt)))
        bias = float(np.mean(pr - gt))
        canon = {"motivated to approach": "approach", "motivated to avoid": "avoid"}.get(dim_name, dim_name)
        print(f"  {canon:10s}: n={len(g)} r={r:.4f} mae={mae:.4f} bias={bias:+.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="results/phase2/multiturn_cot")
    p.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    p.add_argument("--subsample", type=int, default=200)
    p.add_argument("--subsample_seed", type=int, default=42)
    p.add_argument("--n_samples", type=int, default=3)
    args = p.parse_args()
    main(args)
