"""Extract RoBERTa CLS+logits and NLI plausibility features for v3 training & evaluation."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.constants import DATA_PROCESSED_DIR, FEATURES_DIR, RANDOM_SEED, ROBERTA_FINETUNED_DIR
from src.models.nli_encoder import NliPlausibilityEncoder
from src.models.text_encoder import TextEncoder


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    splits = {}
    for s in ("train", "validation", "test"):
        df = pd.read_csv(DATA_PROCESSED_DIR / f"multimodal_{s}.csv")
        splits[s] = df

    # Also sample stratified external real-world news/fact-check/covid slices across sources
    ext_splits = {}
    for s, per_src_cap in (("train", 2000), ("validation", 800), ("test", 800)):
        edf = pd.read_csv(DATA_PROCESSED_DIR / f"external_news_{s}.csv")
        parts = []
        for _, grp in edf.groupby("source"):
            half = per_src_cap // 2
            for lbl in (0, 1):
                sub = grp[grp["2_way_label"] == lbl]
                parts.append(sub.sample(n=min(half, len(sub)), random_state=RANDOM_SEED))
        edf_bal = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
        edf_bal.to_csv(DATA_PROCESSED_DIR / f"external_news_{s}_sample.csv", index=False)
        ext_splits[s] = edf_bal

    # 1. RoBERTa CLS (768) + Classifier Logits (2)
    t0 = time.time()
    print("Extracting fine-tuned RoBERTa CLS + classifier logits...")
    rob = TextEncoder(model_name_or_path=ROBERTA_FINETUNED_DIR, with_classifier_head=True)
    for s, df in splits.items():
        # Note: use raw 'title' when available on val/test? Keep both clean_title (default) and title on val/test!
        emb, logits = rob.encode_with_logits(df["clean_title"].tolist(), batch_size=64)
        np.save(FEATURES_DIR / f"{s}_roberta_cls.npy", emb)
        np.save(FEATURES_DIR / f"{s}_roberta_logits.npy", logits)
        if "title" in df.columns:
            emb_raw, logits_raw = rob.encode_with_logits(df["title"].tolist(), batch_size=64)
            np.save(FEATURES_DIR / f"{s}_roberta_rawtitle_cls.npy", emb_raw)
            np.save(FEATURES_DIR / f"{s}_roberta_rawtitle_logits.npy", logits_raw)
        print(f"  [fakeddit/{s}] roberta_cls={emb.shape}, logits={logits.shape}")

    for s, edf in ext_splits.items():
        emb, logits = rob.encode_with_logits(edf["headline"].tolist(), batch_size=64)
        np.save(FEATURES_DIR / f"ext_{s}_roberta_cls.npy", emb)
        np.save(FEATURES_DIR / f"ext_{s}_roberta_logits.npy", logits)
        np.save(FEATURES_DIR / f"ext_{s}_labels.npy", edf["2_way_label"].to_numpy(dtype=np.int64))
        print(f"  [external/{s}] roberta_cls={emb.shape}")
    del rob
    gc.collect()
    print(f"RoBERTa extraction finished in {time.time() - t0:.1f}s")

    # 2. NLI DeBERTa-v3-small (12 dims)
    t0 = time.time()
    print("Extracting NLI DeBERTa-v3-small plausibility features...")
    nli = NliPlausibilityEncoder()
    for s, df in splits.items():
        feats = nli.encode(df["clean_title"].tolist(), batch_size=64)
        np.save(FEATURES_DIR / f"{s}_nli.npy", feats)
        if "title" in df.columns:
            feats_raw = nli.encode(df["title"].tolist(), batch_size=64)
            np.save(FEATURES_DIR / f"{s}_nli_rawtitle.npy", feats_raw)
        print(f"  [fakeddit/{s}] nli={feats.shape}")

    for s, edf in ext_splits.items():
        feats = nli.encode(edf["headline"].tolist(), batch_size=64)
        np.save(FEATURES_DIR / f"ext_{s}_nli.npy", feats)
        print(f"  [external/{s}] nli={feats.shape}")
    del nli
    gc.collect()
    print(f"NLI extraction finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
