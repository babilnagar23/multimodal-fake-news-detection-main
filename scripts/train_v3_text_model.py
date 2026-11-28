"""Fine-tune RoBERTa-base on subreddit-rebalanced Fakeddit + multi-domain news/fact-check claims."""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.constants import (
    DATA_PROCESSED_DIR,
    MAX_TEXT_LENGTH,
    NEWS_SUBREDDITS,
    RANDOM_SEED,
    ROBERTA_BASE_NAME,
    ROBERTA_FINETUNED_DIR,
    TRAIN_CSV,
    VAL_CSV,
)
from src.models.text_encoder import finetune_text_classifier


def _build_balanced_fakeddit_train(df: pd.DataFrame, target_total: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for sub, grp in df.groupby("subreddit"):
        if sub in NEWS_SUBREDDITS:
            if len(grp) < 600:
                extra_idx = rng.choice(grp.index, size=600 - len(grp), replace=True)
                parts.append(pd.concat([grp, df.loc[extra_idx]]))
            else:
                parts.append(grp)
    news_df = pd.concat(parts).reset_index(drop=True)
    rem_budget = max(target_total - len(news_df), 4000)

    non_news = df[~df["subreddit"].isin(NEWS_SUBREDDITS)]
    per_class = rem_budget // 2
    sampled_non_news = []
    for lbl in (0, 1):
        sub_df = non_news[non_news["2_way_label"] == lbl]
        sampled_non_news.append(sub_df.sample(n=min(per_class, len(sub_df)), random_state=seed))

    combined = pd.concat([news_df] + sampled_non_news, ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _sample_balanced_external(df: pd.DataFrame, per_source_cap: int, seed: int) -> pd.DataFrame:
    parts = []
    for src, grp in df.groupby("source"):
        n_half = per_source_cap // 2
        for lbl in (0, 1):
            sub = grp[grp["2_way_label"] == lbl]
            parts.append(sub.sample(n=min(n_half, len(sub)), random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _augment_style_invariance(texts: list[str], domains: list[str], seed: int) -> list[str]:
    """Make RoBERTa invariant to Fakeddit punctuation stripping and capitalization differences."""
    rng = np.random.default_rng(seed)
    out = []
    for txt, dom in zip(texts, domains):
        r = rng.random()
        if dom == "fakeddit":
            # Augment Fakeddit clean_title with natural sentence-casing / trailing period
            if r < 0.25:
                out.append(txt.capitalize() + ".")
            elif r < 0.45:
                out.append(txt.title())
            else:
                out.append(txt)
        else:
            # Strip punctuation + lowercase on 35% of external claims so punctuation isn't a shortcut
            if r < 0.35:
                cleaned = re.sub(r"[^\w\s]", "", txt).lower()
                out.append(re.sub(r"\s+", " ", cleaned).strip())
            else:
                out.append(txt)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune RoBERTa-base for v3 multi-domain detector.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--fakeddit-cap", type=int, default=10000)
    parser.add_argument("--external-per-source-cap", type=int, default=3400)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--train-seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    fk_tr = pd.read_csv(TRAIN_CSV)
    fk_va = pd.read_csv(VAL_CSV)
    ext_tr = pd.read_csv(DATA_PROCESSED_DIR / "external_news_train.csv")
    ext_va = pd.read_csv(DATA_PROCESSED_DIR / "external_news_validation.csv")

    fk_bal = _build_balanced_fakeddit_train(fk_tr, target_total=args.fakeddit_cap, seed=RANDOM_SEED)
    ext_bal = _sample_balanced_external(ext_tr, per_source_cap=args.external_per_source_cap, seed=RANDOM_SEED)

    texts = fk_bal["clean_title"].astype(str).tolist() + ext_bal["headline"].astype(str).tolist()
    labels = fk_bal["2_way_label"].astype(int).tolist() + ext_bal["2_way_label"].astype(int).tolist()
    domains = ["fakeddit"] * len(fk_bal) + ext_bal["source"].astype(str).tolist()
    texts = _augment_style_invariance(texts, domains, seed=RANDOM_SEED)

    rng = np.random.default_rng(RANDOM_SEED)
    perm = rng.permutation(len(texts))
    texts = [texts[i] for i in perm]
    labels = [labels[i] for i in perm]

    ext_va_bal = _sample_balanced_external(ext_va, per_source_cap=1200, seed=RANDOM_SEED)
    fk_news_va = fk_va[fk_va["subreddit"].isin(NEWS_SUBREDDITS)]

    print(
        f"Fine-tuning RoBERTa-base on {len(texts)} headlines "
        f"(Fakeddit={len(fk_bal)}, External={len(ext_bal)}, sources={ext_bal['source'].value_counts().to_dict()})..."
    )
    summary = finetune_text_classifier(
        train_texts=texts,
        train_labels=labels,
        val_texts=fk_va["clean_title"].tolist(),
        val_labels=fk_va["2_way_label"].astype(int).tolist(),
        output_dir=ROBERTA_FINETUNED_DIR,
        base_model=ROBERTA_BASE_NAME,
        max_length=MAX_TEXT_LENGTH,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.train_seed,
        init_from=args.init_from,
        extra_val_sets={
            "real_news_val": (ext_va_bal["headline"].tolist(), ext_va_bal["2_way_label"].astype(int).tolist()),
            "fakeddit_news_sub": (fk_news_va["title"].tolist(), fk_news_va["2_way_label"].astype(int).tolist()),
        },
    )
    print("RoBERTa fine-tuning complete:", summary["best_selection_score"])


if __name__ == "__main__":
    main()
