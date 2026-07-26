"""
Phase 3.1: Systematic prompt sensitivity ablation.

Tests how different prompt components affect emotion prediction quality.
Runs on LAI-GAI 200-image subset for efficiency.

Ablation factors:
  A. System role: affective_scientist | neutral | clinical | none
  B. Definition: with_definition | without_definition
  C. Output format: number_only | json | free_text
  D. Scale anchors: numeric_only | with_anchors

Full factorial: 4 × 2 × 3 × 2 = 48 conditions
Each condition: 200 imgs × 6 dims × n=3 → ~3600 queries per condition

Usage:
    python scripts/phase3/prompt_ablation.py \
        --output_dir results/phase3/prompt_ablation \
        --subsample 200 \
        --n_samples 3
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image
from scipy.stats import pearsonr
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# ── Dimension definitions (Nowicki) ──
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

SCALE = 7

# ── Prompt component variants ──

SYSTEM_ROLES = {
    "affective_scientist": (
        "You are an affective scientist tasked with rating images on specific affective dimensions.\n"
        "Your goal is to rate how much the specified emotion or affective dimension the provided picture would elicit in an average person.\n"
        f"Use a scale from 1 (very low) to {SCALE} (very high) for the rating.\n"
        "Base your rating on the definition provided in the user prompt. Be precise in your rating, don't use fixed parameters or heuristics, focus on nuanced assessment.\n"
        f"Output Format: VERY IMPORTANT - Respond ONLY with the single numerical rating (1-{SCALE}) for the dimension requested in the user prompt. Do NOT include the name of the dimension, any explanations, apologies, introductions, or any other text. Just one number."
    ),
    "neutral": (
        f"You will rate images on emotional dimensions using a 1-{SCALE} scale. "
        f"Respond with only a single number (1-{SCALE})."
    ),
    "clinical": (
        "You are a clinical psychologist conducting a standardized assessment of emotional responses to visual stimuli.\n"
        f"Rate each image on the specified dimension using a {SCALE}-point Likert scale (1 = very low, {SCALE} = very high).\n"
        "Base your assessment on how an average healthy adult would respond. Be objective and precise.\n"
        f"Respond with only the numerical rating (1-{SCALE}), no other text."
    ),
    "none": "",
}

USER_TEMPLATES = {
    "with_definition": {
        "number_only": (
            "Please rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
            "Definition: {emotion_name} is {definition}\n"
            "Provide only the single numerical rating (1-{scale})."
        ),
        "json": (
            "Please rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
            "Definition: {emotion_name} is {definition}\n"
            'Respond in JSON format: {{"rating": <number>}}'
        ),
        "free_text": (
            "Please rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
            "Definition: {emotion_name} is {definition}\n"
            "First briefly explain your reasoning, then give your rating."
        ),
    },
    "without_definition": {
        "number_only": (
            "Rate this image for **{emotion_name}** on a scale of 1-{scale}.\n"
            "Provide only the single numerical rating."
        ),
        "json": (
            "Rate this image for **{emotion_name}** on a scale of 1-{scale}.\n"
            'Respond in JSON format: {{"rating": <number>}}'
        ),
        "free_text": (
            "Rate this image for **{emotion_name}** on a scale of 1-{scale}.\n"
            "First briefly explain your reasoning, then give your rating."
        ),
    },
}

SCALE_ANCHORS = {
    "numeric_only": "",  # no extra anchor text
    "with_anchors": " (1=not at all, 4=moderately, {scale}=extremely)",
}


def load_image_tensor(image_path, image_size=448):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose([transform])(Image.open(image_path).convert("RGB")).unsqueeze(0).to(torch.float16)


def query_model(model, tokenizer, pv, question, n_samples, temperature, scale, device):
    pv = pv.to(device)
    gen_cfg = dict(
        max_new_tokens=50,  # longer for free_text
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    values = []
    for _ in range(n_samples):
        try:
            response = model.chat(tokenizer=tokenizer, pixel_values=pv,
                                  question=question, generation_config=gen_cfg)
        except Exception:
            response = ""
        # Extract number from various formats
        m = re.search(r'"rating"\s*:\s*(\d+)', response)  # JSON format
        if not m:
            m = re.search(r'\b([1-7])\b', response)  # Any single digit 1-7
        if not m:
            m = re.search(r'\d+', response)
        if m:
            v = int(m.group(1) if m.lastindex else m.group())
            if 1 <= v <= scale:
                values.append(float(v))
    return values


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
    device = torch.device("cuda")

    # Load model once
    print(f"Loading {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModel.from_pretrained(
        args.model_id, torch_dtype=torch.float16,
        trust_remote_code=True, low_cpu_mem_usage=False,
    ).cuda().eval()
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    df = load_laigai(args.subsample, args.subsample_seed)
    print(f"LAI-GAI: {len(df)} images")

    # Generate all conditions
    sys_roles = [r for r in SYSTEM_ROLES.keys()
                 if not args.only_system_roles or r in args.only_system_roles]
    defns = args.only_definitions or ["with_definition", "without_definition"]
    fmts = ["number_only", "json"] if args.skip_free_text else ["number_only", "json", "free_text"]
    if args.only_output_formats:
        fmts = [f for f in fmts if f in args.only_output_formats]
    anchors = args.only_anchors or list(SCALE_ANCHORS.keys())

    conditions = list(itertools.product(sys_roles, defns, fmts, anchors))
    print(f"Total conditions: {len(conditions)}")

    # Slice by start/max
    if args.start_condition > 0:
        conditions = conditions[args.start_condition:]
        print(f"Starting from condition index {args.start_condition}")
    if args.max_conditions > 0:
        conditions = conditions[:args.max_conditions]
        print(f"Running first {len(conditions)} conditions")

    all_results = []

    for ci, (sys_role, defn_mode, out_fmt, anchor_mode) in enumerate(conditions):
        cond_name = f"{sys_role}__{defn_mode}__{out_fmt}__{anchor_mode}"
        print(f"\n[{ci+1}/{len(conditions)}] {cond_name}")

        # Set system message
        sys_msg = SYSTEM_ROLES[sys_role]
        if sys_msg:
            model.system_message = sys_msg
        else:
            model.system_message = ""

        # Build prompts for all dims
        template = USER_TEMPLATES[defn_mode][out_fmt]
        anchor_suffix = SCALE_ANCHORS[anchor_mode].format(scale=SCALE) if anchor_mode == "with_anchors" else ""

        dim_results = {dim: {"preds": [], "gts": []} for dim in DIM_DEFINITIONS}
        parse_failures = 0

        for i, row in df.iterrows():
            if i % 50 == 0:
                print(f"  [{i}/{len(df)}]")
            pv = load_image_tensor(str(row["image_path"]))

            for dim_name, defn in DIM_DEFINITIONS.items():
                gt_col = GT_COL_MAP[dim_name]
                if pd.isna(row[gt_col]):
                    continue

                prompt = template.format(
                    emotion_name=dim_name + anchor_suffix,
                    definition=defn,
                    scale=SCALE,
                )

                vals = query_model(model, tokenizer, pv, prompt,
                                   args.n_samples, args.temperature, SCALE, device)
                if vals:
                    dim_results[dim_name]["preds"].append(statistics.mean(vals))
                    dim_results[dim_name]["gts"].append(float(row[gt_col]))
                else:
                    parse_failures += 1

        # Compute metrics per dim
        cond_metrics = {
            "condition": cond_name,
            "system_role": sys_role,
            "definition": defn_mode,
            "output_format": out_fmt,
            "scale_anchor": anchor_mode,
            "parse_failures": parse_failures,
        }
        for dim_name in DIM_DEFINITIONS:
            preds = dim_results[dim_name]["preds"]
            gts = dim_results[dim_name]["gts"]
            if len(preds) < 10:
                continue
            r, _ = pearsonr(gts, preds)
            mae = np.mean(np.abs(np.array(gts) - np.array(preds)))
            bias = np.mean(np.array(preds) - np.array(gts))
            canonical = {"motivated to approach": "approach", "motivated to avoid": "avoid"}.get(dim_name, dim_name)
            cond_metrics[f"{canonical}_r"] = round(r, 4)
            cond_metrics[f"{canonical}_mae"] = round(mae, 4)
            cond_metrics[f"{canonical}_bias"] = round(bias, 4)

        # Average across dims
        r_vals = [v for k, v in cond_metrics.items() if k.endswith("_r") and isinstance(v, float)]
        mae_vals = [v for k, v in cond_metrics.items() if k.endswith("_mae") and isinstance(v, float)]
        if r_vals:
            cond_metrics["avg_r"] = round(np.mean(r_vals), 4)
            cond_metrics["avg_mae"] = round(np.mean(mae_vals), 4)

        all_results.append(cond_metrics)
        print(f"  → avg_r={cond_metrics.get('avg_r', 'N/A')} avg_mae={cond_metrics.get('avg_mae', 'N/A')} "
              f"parse_fail={parse_failures}")

    # Save
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(out_dir / "ablation_results.csv", index=False)
    with open(out_dir / "ablation_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {len(all_results)} conditions to {out_dir}")

    # Print summary: effect of each factor
    if len(results_df) > 1 and "avg_r" in results_df.columns:
        print("\n" + "=" * 60)
        print("FACTOR EFFECTS ON avg_r")
        print("=" * 60)
        for factor in ["system_role", "definition", "output_format", "scale_anchor"]:
            print(f"\n  {factor}:")
            for val, grp in results_df.groupby(factor):
                print(f"    {val:25s}: avg_r={grp['avg_r'].mean():.4f} avg_mae={grp['avg_mae'].mean():.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="results/phase3/prompt_ablation")
    p.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    p.add_argument("--subsample", type=int, default=200)
    p.add_argument("--subsample_seed", type=int, default=42)
    p.add_argument("--n_samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--max_conditions", type=int, default=0,
                   help="Limit number of conditions to test (0=all 48)")
    p.add_argument("--start_condition", type=int, default=0,
                   help="Skip first N conditions (for resuming)")
    p.add_argument("--only_system_roles", nargs="*", default=None)
    p.add_argument("--only_definitions", nargs="*", default=None)
    p.add_argument("--only_output_formats", nargs="*", default=None)
    p.add_argument("--only_anchors", nargs="*", default=None)
    p.add_argument("--skip_free_text", action="store_true")
    args = p.parse_args()
    main(args)
