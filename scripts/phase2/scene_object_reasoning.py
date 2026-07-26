"""
Phase 2.2: Scene-Object reasoning — does forcing structured CoT break
prototype anchoring observed in Phase 2.1?

Hypothesis: if the high overall r of VLM zero-shot comes from category
recognition (as Phase 2.1 showed), forcing the model to explicitly reason
about scene composition and affective cues before rating should improve
within-category ranking and raise mid-class recall.

Conditions (on same 200 LAI-GAI images, same n=3 samples):
  - direct:   Phase 1.1 baseline prompt (definition + number_only)
  - cot_json: "First describe scene, affective cues, then rate" via JSON

Metrics per condition:
  - Overall Pearson r, MAE, bias per dimension
  - 3-class discretization recall (low/med/high)
  - Within-dominant-emotion r (Phase 2.1 key metric)
  - Mean pred_std (mode collapse indicator)

Output: results/phase2/scene_object/{direct,cot_json}/predictions.csv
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
    "You are an affective scientist tasked with rating images on specific affective dimensions.\n"
    "Your goal is to rate how much the specified emotion or affective dimension the provided picture would elicit in an average person.\n"
    f"Use a scale from 1 (very low) to {SCALE} (very high) for the rating.\n"
    "Base your rating on the definition provided in the user prompt. Be precise in your rating, don't use fixed parameters or heuristics, focus on nuanced assessment."
)

PROMPT_DIRECT = (
    "Please rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
    "Definition: {emotion_name} is {definition}\n"
    "Provide only the single numerical rating (1-{scale})."
)

PROMPT_COT_JSON = (
    "Rate this image for **{emotion_name}** on a scale of 1-{scale} for an average person.\n"
    "Definition: {emotion_name} is {definition}\n\n"
    "Analyze the image carefully before rating. Respond in JSON format exactly:\n"
    '{{"scene": "<one sentence describing the main scene and subjects>", '
    '"affective_cues": "<one sentence identifying visual cues relevant to {emotion_name}>", '
    '"reasoning": "<one sentence explaining why you chose the rating>", '
    '"rating": <integer 1-{scale}>}}'
)


def load_image_tensor(path, size=448):
    t = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t(Image.open(path).convert("RGB")).unsqueeze(0).to(torch.float16)


def parse_rating(resp: str, scale: int):
    # Try JSON "rating": N first
    m = re.search(r'"rating"\s*:\s*(\d+)', resp)
    if m:
        v = int(m.group(1))
        if 1 <= v <= scale:
            return v, resp
    # Fallback: last integer in response
    nums = re.findall(r'\b(\d+)\b', resp)
    for n in reversed(nums):
        v = int(n)
        if 1 <= v <= scale:
            return v, resp
    return None, resp


def query(model, tokenizer, pv, question, n_samples, temperature, scale, max_new_tokens):
    gen_cfg = dict(
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    values, raw_first = [], ""
    for i in range(n_samples):
        try:
            resp = model.chat(tokenizer=tokenizer, pixel_values=pv,
                              question=question, generation_config=gen_cfg)
        except Exception:
            resp = ""
        v, _ = parse_rating(resp, scale)
        if i == 0:
            raw_first = resp
        if v is not None:
            values.append(float(v))
    return values, raw_first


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


def run_condition(cond_name, prompt_template, max_tokens, model, tokenizer, df, args, out_root):
    print(f"\n{'=' * 70}\nCondition: {cond_name}\n{'=' * 70}")
    out = out_root / cond_name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    n = len(df)
    for i, row in df.iterrows():
        if i % 20 == 0:
            print(f"  [{i}/{n}]")
        pv = load_image_tensor(str(row["image_path"])).cuda()
        for dim_name, defn in DIM_DEFINITIONS.items():
            gt_col = GT_COL_MAP[dim_name]
            if pd.isna(row[gt_col]):
                continue
            prompt = prompt_template.format(
                emotion_name=dim_name, definition=defn, scale=SCALE,
            )
            vals, first_resp = query(model, tokenizer, pv, prompt,
                                     args.n_samples, args.temperature, SCALE, max_tokens)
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
                "first_response": first_resp[:500],  # for debugging CoT quality
            })
    df_out = pd.DataFrame(rows)
    df_out["signed_error"] = df_out["pred_mean"] - df_out["gt"]
    df_out["abs_error"] = df_out["signed_error"].abs()
    df_out.to_csv(out / "predictions.csv", index=False)
    print(f"Saved {len(df_out)} predictions to {out}")

    # Summary
    summary = {}
    for dim_name in DIM_DEFINITIONS:
        g = df_out[df_out["dim_name"] == dim_name]
        if len(g) < 10:
            continue
        gt = g["gt"].values
        pr = g["pred_mean"].values
        r = float(pearsonr(gt, pr)[0])
        mae = float(np.mean(np.abs(pr - gt)))
        bias = float(np.mean(pr - gt))
        canon = {"motivated to approach": "approach", "motivated to avoid": "avoid"}.get(dim_name, dim_name)
        summary[canon] = {"r": round(r, 4), "mae": round(mae, 4), "bias": round(bias, 4),
                          "mean_std": round(float(g["pred_std"].mean()), 4)}
        print(f"  {canon:10s}: r={r:.4f} mae={mae:.4f} bias={bias:+.4f} mean_std={g['pred_std'].mean():.4f}")
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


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

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results = {}
    if "direct" in args.conditions:
        results["direct"] = run_condition(
            "direct", PROMPT_DIRECT, 50, model, tokenizer, df, args, out_root)
    if "cot_json" in args.conditions:
        results["cot_json"] = run_condition(
            "cot_json", PROMPT_COT_JSON, 250, model, tokenizer, df, args, out_root)

    # Side-by-side comparison
    with open(out_root / "comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    if len(results) >= 2:
        print("\n" + "=" * 70 + "\nDIRECT vs COT_JSON\n" + "=" * 70)
        dims = sorted(set().union(*[r.keys() for r in results.values()]))
        for dim in dims:
            d = results.get("direct", {}).get(dim, {})
            c = results.get("cot_json", {}).get(dim, {})
            if not d or not c:
                continue
            print(f"  {dim:10s}: r {d['r']:.3f}→{c['r']:.3f} "
                  f"mae {d['mae']:.3f}→{c['mae']:.3f} "
                  f"bias {d['bias']:+.3f}→{c['bias']:+.3f} "
                  f"std {d['mean_std']:.3f}→{c['mean_std']:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="results/phase2/scene_object")
    p.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    p.add_argument("--subsample", type=int, default=200)
    p.add_argument("--subsample_seed", type=int, default=42)
    p.add_argument("--n_samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--conditions", nargs="+", default=["direct", "cot_json"])
    args = p.parse_args()
    main(args)
