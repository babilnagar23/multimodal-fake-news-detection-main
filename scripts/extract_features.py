"""Extract aligned text, CLIP image/text, similarity, and domain features."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.constants import (
    DATA_PROCESSED_DIR,
    DISTILBERT_BASE_NAME,
    DISTILBERT_FINETUNED_DIR,
    FEATURES_DIR,
)
from src.inference.preprocessing import encode_domain_features
from src.models.image_encoder import ClipMultimodalEncoder
from src.models.text_encoder import TextEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract aligned multimodal features.")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--image-batch-size", type=int, default=32)
    args = parser.parse_args()

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    dfs: dict[str, pd.DataFrame] = {}
    for split in args.splits:
        csv_path = DATA_PROCESSED_DIR / f"multimodal_{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing prepared split manifest: {csv_path}")
        df = pd.read_csv(csv_path)
        df["id"] = df["id"].astype(str)
        dfs[split] = df
        np.save(FEATURES_DIR / f"{split}_ids.npy", df["id"].to_numpy())
        np.save(FEATURES_DIR / f"{split}_labels.npy", df["2_way_label"].to_numpy(dtype=np.int64))
        domain_arr, _ = encode_domain_features(df["domain"].tolist() if "domain" in df.columns else [""] * len(df))
        np.save(FEATURES_DIR / f"{split}_domain.npy", domain_arr)
        print(f"[{split}] Loaded {len(df)} records and saved IDs/labels/domain.")

    # 1. Base DistilBERT features
    t0 = time.time()
    print("Extracting base DistilBERT features...")
    base_enc = TextEncoder(model_name_or_path=DISTILBERT_BASE_NAME)
    for split, df in dfs.items():
        feats = base_enc.encode(df["clean_title"].tolist(), batch_size=args.text_batch_size)
        np.save(FEATURES_DIR / f"{split}_distilbert_base.npy", feats)
        print(f"  [{split}] distilbert_base: {feats.shape}")
    del base_enc
    gc.collect()
    print(f"Base DistilBERT extraction finished in {time.time() - t0:.1f}s")

    # 2. Fine-tuned DistilBERT features (if checkpoint exists)
    if (DISTILBERT_FINETUNED_DIR / "config.json").is_file():
        t0 = time.time()
        print("Extracting fine-tuned DistilBERT features...")
        ft_enc = TextEncoder(model_name_or_path=DISTILBERT_FINETUNED_DIR)
        for split, df in dfs.items():
            feats = ft_enc.encode(df["clean_title"].tolist(), batch_size=args.text_batch_size)
            np.save(FEATURES_DIR / f"{split}_distilbert_finetuned.npy", feats)
            print(f"  [{split}] distilbert_finetuned: {feats.shape}")
        del ft_enc
        gc.collect()
        print(f"Fine-tuned DistilBERT extraction finished in {time.time() - t0:.1f}s")
    else:
        print("WARNING: Fine-tuned DistilBERT checkpoint not found; skipping finetuned feature extraction.")

    # 3. CLIP image + text embeddings and cosine similarity
    t0 = time.time()
    print("Extracting CLIP image, text, and cross-modal similarity features...")
    clip_enc = ClipMultimodalEncoder()
    for split, df in dfs.items():
        img_feats = clip_enc.encode_images(df["image_path"].tolist(), batch_size=args.image_batch_size)
        txt_feats = clip_enc.encode_texts(df["clean_title"].tolist(), batch_size=args.text_batch_size)
        sim_feats = clip_enc.cosine_similarity(img_feats, txt_feats)
        np.save(FEATURES_DIR / f"{split}_clip_image.npy", img_feats)
        np.save(FEATURES_DIR / f"{split}_clip_text.npy", txt_feats)
        np.save(FEATURES_DIR / f"{split}_clip_similarity.npy", sim_feats)
        print(f"  [{split}] clip_image={img_feats.shape}, clip_sim={sim_feats.shape}")
    del clip_enc
    gc.collect()
    print(f"CLIP extraction finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
