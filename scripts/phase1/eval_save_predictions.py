"""
Phase 1.1: Zero-shot evaluation saving per-image predictions for bias analysis.

Runs Nowicki protocol on a specified dataset, saves per-image predictions as CSV
for downstream calibration and bias analysis.

Supports: laigai (7-point, 6 dims), iaps (9-point, 2 dims), naps (7-point, 2 dims)

Output: {output_dir}/predictions.csv with columns:
  image_path, dim_name, gt, pred_mean, pred_std, pred_samples, signed_error
"""
from __future__ import annotations

import argparse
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
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoTokenizer

# ── Nowicki protocol (reuse from eval_zeroshot_nowicki_protocol.py) ──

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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# ── Dataset configs ──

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


def load_image_tensor(image_path: str, image_size: int = 448) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0).to(torch.float16)


def query_dimension(model, tokenizer, pv, question, n_samples, temperature, scale, device):
    pv = pv.to(device)
    gen_cfg = dict(
        max_new_tokens=5,
        do_sample=(temperature > 0),
        temperature=temperature if temperature > 0 else 1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    values = []
    for _ in range(n_samples):
        try:
            response = model.chat(
                tokenizer=tokenizer, pixel_values=pv,
                question=question, generation_config=gen_cfg,
            )
        except Exception as exc:
            # Previously this swallowed everything and returned "", which turned a
            # hard incompatibility into a silent no-op: the run kept going, produced
            # no rows, and burned an hour of GPU before anyone noticed. Surface the
            # first failure and stop pretending the model answered.
            if not getattr(query_dimension, "_warned", False):
                query_dimension._warned = True
                print(f"\n[generation error] {type(exc).__name__}: {exc}", flush=True)
            raise
        m = re.search(r"\d+", response)
        if m:
            v = int(m.group())
            if 1 <= v <= scale:
                values.append(float(v))
    return values


def load_dataset(dataset_name: str, subsample: int = 0, seed: int = 42,
                 manifest: str | None = None) -> pd.DataFrame:
    splits_dir = Path(f"/scr/user/lyz9273/LAI-GAI-vlm/data/splits/{dataset_name}")
    parts = []
    for s in ("train", "val", "test"):
        p = splits_dir / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    if dataset_name == "laigai":
        df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)
    elif dataset_name == "iaps":
        df = df[df["dataset_name"] == "iaps"].reset_index(drop=True)
    elif dataset_name == "naps":
        df = df[df["dataset_name"] == "naps"].reset_index(drop=True)
    if manifest is not None:
        wanted = set(pd.read_csv(manifest)["image_path"].astype(str).tolist())
        before = len(df)
        df = df[df["image_path"].astype(str).isin(wanted)].reset_index(drop=True)
        print(f"[manifest] filtered {before} → {len(df)} (manifest={manifest})")
        if len(df) != len(wanted):
            missing = wanted - set(df["image_path"].astype(str))
            print(f"[manifest] WARNING: {len(missing)} manifest paths not in splits", flush=True)
    elif subsample > 0 and subsample < len(df):
        df = df.sample(n=subsample, random_state=seed).reset_index(drop=True)
    return df


def main(args):
    # Explicit seeds for VLM sampling reproducibility
    # (subsample_seed only controls image selection, NOT generation randomness)
    import random as _random
    _random.seed(args.gen_seed)
    np.random.seed(args.gen_seed)
    torch.manual_seed(args.gen_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.gen_seed)
    print(f"[seed] gen_seed={args.gen_seed} applied to python/numpy/torch")

    device = torch.device("cuda")
    dataset_name = args.dataset

    # Dataset-specific config
    if dataset_name == "laigai":
        dims = LAIGAI_DIMS
        scale = 7
    elif dataset_name == "iaps":
        dims = IAPS_DIMS
        scale = 9
    elif dataset_name == "naps":
        dims = NAPS_DIMS
        # NAPS valence/arousal norms are collected on the 1-9 SAM scale
        # (Marchewka et al.); the stored *_raw ground truth spans 1.33-8.54.
        # Prompting on 1-7 caps the model below the range it is scored against
        # and inflates MAE, so the prompt scale must match the norms.
        scale = 9
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Load model
    print(f"Loading {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    def _ensure_generate(m):
        """InternVL2.5 ships remote code whose language model does not inherit
        GenerationMixin. transformers 4.50 stopped supplying it implicitly, so
        .generate() is simply absent and every call raises. Re-add it rather than
        pinning transformers, which the rest of the panel depends on."""
        from transformers import GenerationConfig
        from transformers.generation.utils import GenerationMixin
        lm = getattr(m, "language_model", None)
        if lm is not None and not isinstance(lm, GenerationMixin):
            lm.__class__ = type(lm.__class__.__name__,
                                (lm.__class__, GenerationMixin), {})
            print("[patch] added GenerationMixin to "
                  f"{lm.__class__.__bases__[0].__name__}", flush=True)
        # Attaching the mixin to an already-constructed instance does not give it a
        # generation_config; that is normally set during from_pretrained, which ran
        # before the class changed. Without it generate() dereferences None.
        if lm is not None and getattr(lm, "generation_config", None) is None:
            lm.generation_config = GenerationConfig.from_model_config(lm.config)
            print("[patch] built generation_config from model config", flush=True)
        return m

    model = AutoModel.from_pretrained(
        args.model_id, torch_dtype=torch.float16,
        trust_remote_code=True, low_cpu_mem_usage=False,
    ).cuda().eval()
    model = _ensure_generate(model)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.system_message = SYSTEM_TEMPLATE.format(scale=scale)
    print(f"System message set for scale={scale}")

    # Load data
    if args.dims:
        wanted = {d.strip() for d in args.dims.split(",")}
        dims = {k: v for k, v in dims.items() if k in wanted}
        if not dims:
            raise SystemExit(f"--dims={args.dims!r} matched no keys in dataset dims")
        print(f"[dims-filter] running on {list(dims.keys())} only")

    # The reference run scored 480 of the 847 LAI-GAI images. Every other panel
    # model is restricted to that set, so this one must be too or the comparison is
    # not like-for-like -- and scoring all 847 would also waste 76% of the compute.
    df = load_dataset(dataset_name, args.subsample, args.subsample_seed, args.manifest)
    print(f"Dataset {dataset_name}: {len(df)} images, {len(dims)} dims, scale=1-{scale}")

    # Build prompts
    dim_prompts = {
        name: USER_TEMPLATE.format(emotion_name=name, definition=defn, scale=scale)
        for name, (_, defn) in dims.items()
    }

    # Run evaluation, save per-image predictions.
    # Written incrementally so a job killed at the wall clock hands over to the next
    # one: the short QOS caps a job at an hour, less than a full run. Only whole
    # images are committed, so a resume never sees a half-scored image.
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "predictions.csv"

    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        counts = prev.groupby("image_path").dim_name.nunique()
        done = set(counts[counts >= len(dims)].index)
        print(f"[resume] {len(prev)} rows on disk, {len(done)} images complete")
        df = df[~df["image_path"].isin(done)].reset_index(drop=True)
        if df.empty:
            print("nothing left to do")
            return

    def flush(batch):
        if batch:
            pd.DataFrame(batch).to_csv(out_csv, mode="a", index=False,
                                       header=not out_csv.exists())

    rows, pending = [], []
    parse_failures = 0

    for i, row in df.iterrows():
        if i % 25 == 0:
            print(f"  [{i}/{len(df)}]", flush=True)
        pv = load_image_tensor(str(row["image_path"]))
        img_rows = []

        for dim_name, prompt in dim_prompts.items():
            gt_col = dims[dim_name][0]
            if gt_col not in df.columns or pd.isna(row[gt_col]):
                continue
            gt = float(row[gt_col])
            vals = query_dimension(model, tokenizer, pv, prompt,
                                   args.n_samples, args.temperature, scale, device)
            if vals:
                pred_mean = statistics.mean(vals)
                pred_std = statistics.stdev(vals) if len(vals) > 1 else 0.0
                img_rows.append({
                    "image_path": row["image_path"],
                    "dataset": dataset_name,
                    "dim_name": dim_name,
                    "gt": gt,
                    "pred_mean": pred_mean,
                    "pred_std": pred_std,
                    "pred_n_valid": len(vals),
                    "pred_samples": json.dumps(vals),
                    "signed_error": pred_mean - gt,
                    "abs_error": abs(pred_mean - gt),
                })
            else:
                parse_failures += 1

        rows.extend(img_rows)
        pending.extend(img_rows)
        if len(pending) >= 60:          # roughly every ten images
            flush(pending)
            pending = []

    flush(pending)
    pred_df = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(rows)
    print(f"\nSaved {len(pred_df)} predictions to {out_csv}")
    print(f"Parse failures: {parse_failures}")

    # Also save aggregate results.json
    results = {
        "dataset": dataset_name,
        "model": args.model_id,
        # From the accumulated file, not this run's remaining slice,
        # which would undercount after a resume.
        "n_images": int(pred_df["image_path"].nunique()) if len(pred_df) else 0,
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "scale": scale,
        "parse_failures": parse_failures,
    }
    for dim_name in dims:
        sub = pred_df[pred_df["dim_name"] == dim_name]
        if len(sub) < 10:
            continue
        r, _ = pearsonr(sub["gt"], sub["pred_mean"])
        s, _ = spearmanr(sub["gt"], sub["pred_mean"])
        mae = sub["abs_error"].mean()
        mean_signed = sub["signed_error"].mean()
        canonical = {"motivated to approach": "approach", "motivated to avoid": "avoid",
                     "emotional valence": "valence", "emotional arousal": "arousal"}.get(dim_name, dim_name)
        results[f"{canonical}_pearson_r"] = float(r)
        results[f"{canonical}_spearman_r"] = float(s)
        results[f"{canonical}_mae"] = float(mae)
        results[f"{canonical}_mean_signed_error"] = float(mean_signed)
        results[f"{canonical}_pred_mean"] = float(sub["pred_mean"].mean())
        results[f"{canonical}_pred_std"] = float(sub["pred_mean"].std())
        results[f"{canonical}_gt_mean"] = float(sub["gt"].mean())
        results[f"{canonical}_gt_std"] = float(sub["gt"].std())
        print(f"  {dim_name:28s}: r={r:.4f} mae={mae:.4f} bias={mean_signed:+.4f} (n={len(sub)})")

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {out_dir / 'results.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["laigai", "iaps", "naps"])
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    p.add_argument("--n_samples", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--subsample", type=int, default=0)
    p.add_argument("--subsample_seed", type=int, default=42)
    p.add_argument("--manifest", type=str, default=None,
                   help="CSV with image_path column; overrides --subsample when set.")
    p.add_argument("--gen_seed", type=int, default=42,
                   help="Seed for python/numpy/torch controlling VLM sampling.")
    p.add_argument("--dims", type=str, default=None,
                   help="Comma-separated dim names to include; defaults to all. "
                        "For n=50 arousal-only replication use --dims aroused")
    args = p.parse_args()
    main(args)
