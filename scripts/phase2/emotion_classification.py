"""
Phase 2.3 prep: VLM zero-shot emotion classification for closed-loop
context calibration.

We need a category label at inference time to apply per-category
calibrators. Instead of assuming oracle labels, query the VLM once per
image for the dominant discrete emotion, then use the predicted label
as the calibration key. Compare to oracle context calibration.

Design: 480 LAI-GAI images (same subset as Phase 1.1), single query per
image asking to pick one of the 12 LAI-GAI discrete emotions. n=3 majority
vote for stability.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import torch
from torchvision import transforms
from PIL import Image
from transformers import AutoModel, AutoTokenizer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISCRETE = [
    "amusement", "awe", "anger", "attachment_love", "craving", "disgust",
    "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness",
]

DISCRETE_DISPLAY = {
    "attachment_love": "attachment love",
    "nurturant_love": "nurturant love",
}

SYSTEM_MSG = (
    "You are an affective scientist classifying images by the dominant emotion "
    "they elicit in an average viewer. Choose the single best-matching category "
    "from the provided list."
)

PROMPT = (
    "Which ONE of the following emotions is the most dominant response an average "
    "person would feel when viewing this image?\n\n"
    "Choices: amusement, awe, anger, attachment love, craving, disgust, "
    "excitement, fear, joy, neutral, nurturant love, sadness\n\n"
    "Respond with ONLY the single emotion word (or two-word phrase for "
    "'attachment love' / 'nurturant love'). No explanation, no punctuation."
)


def load_image_tensor(path, size=448):
    t = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t(Image.open(path).convert("RGB")).unsqueeze(0).to(torch.float16).cuda()


def parse_emotion(resp: str) -> str | None:
    r = resp.lower().strip()
    r = re.sub(r'[^\w\s]', '', r)
    # check two-word phrases first
    if "attachment love" in r or "attachmentlove" in r:
        return "attachment_love"
    if "nurturant love" in r or "nurturantlove" in r:
        return "nurturant_love"
    for e in DISCRETE:
        if e in ("attachment_love", "nurturant_love"):
            continue
        if re.search(rf'\b{e}\b', r):
            return e
    return None


def load_laigai(subsample=480, seed=42):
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

    gen_cfg = dict(max_new_tokens=10, do_sample=True, temperature=0.3,
                   pad_token_id=tokenizer.eos_token_id)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, row in df.iterrows():
        if i % 40 == 0:
            print(f"  [{i}/{len(df)}]")
        pv = load_image_tensor(str(row["image_path"]))
        votes = []
        raw = []
        for _ in range(args.n_samples):
            try:
                resp = model.chat(tokenizer=tokenizer, pixel_values=pv,
                                  question=PROMPT, generation_config=gen_cfg)
            except Exception:
                resp = ""
            raw.append(resp)
            e = parse_emotion(resp)
            if e:
                votes.append(e)
        if not votes:
            pred_emotion = None
        else:
            # Majority vote
            from collections import Counter
            pred_emotion = Counter(votes).most_common(1)[0][0]
        rows.append({
            "image_path": row["image_path"],
            "predicted_emotion": pred_emotion,
            "n_valid_votes": len(votes),
            "votes": json.dumps(votes),
            "raw": json.dumps(raw),
        })

    pd.DataFrame(rows).to_csv(out / "emotion_classification.csv", index=False)
    print(f"Saved {len(rows)} classifications to {out}")

    # Quick agreement check vs oracle (if splits metadata available)
    meta_parts = []
    splits_dir = Path("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai")
    for s in ("train", "val", "test"):
        p = splits_dir / f"{s}.csv"
        if p.exists():
            meta_parts.append(pd.read_csv(p))
    if meta_parts:
        meta = pd.concat(meta_parts, ignore_index=True).drop_duplicates(subset=["image_path"])
        disc_cols = [f"{e}_mean" for e in DISCRETE]
        meta["oracle_emotion"] = meta[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
        merged = pd.DataFrame(rows).merge(meta[["image_path", "oracle_emotion"]],
                                          on="image_path", how="left")
        valid = merged.dropna(subset=["predicted_emotion", "oracle_emotion"])
        agree = (valid["predicted_emotion"] == valid["oracle_emotion"]).mean()
        print(f"\nAgreement with oracle dominant emotion: {agree:.2%}")
        print("Confusion (top mispredictions):")
        confusion = valid.groupby(["oracle_emotion", "predicted_emotion"]).size().reset_index(name="n")
        print(confusion[confusion["oracle_emotion"] != confusion["predicted_emotion"]]
              .sort_values("n", ascending=False).head(15).to_string(index=False))
        merged.to_csv(out / "classification_with_oracle.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="results/phase2/emotion_classification")
    p.add_argument("--model_id", default="OpenGVLab/InternVL3_5-8B")
    p.add_argument("--subsample", type=int, default=480)
    p.add_argument("--subsample_seed", type=int, default=42)
    p.add_argument("--n_samples", type=int, default=3)
    args = p.parse_args()
    main(args)
