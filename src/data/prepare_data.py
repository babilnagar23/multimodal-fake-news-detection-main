"""Reproducible stratified dataset preparation without head(2000) truncation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from src.constants import RANDOM_SEED
from src.inference.preprocessing import normalize_text


def prepare_eligible_records(
    csv_path: Path,
    limit: Optional[int] = None,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Clean records with valid image URLs and apply optional stratified sampling.

    When limit is None or >= eligible rows, returns all eligible records.
    When limit < eligible rows, performs balanced stratified sampling across
    (2_way_label, subreddit) so every class and source community is preserved.
    """
    df = pd.read_csv(csv_path).copy()
    df["id"] = df["id"].astype(str)
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    df = df[df["image_url"].notna()].copy()
    df["clean_title_norm"] = df["clean_title"].apply(normalize_text)
    df = df[df["clean_title_norm"] != ""].reset_index(drop=True)

    if limit is not None and limit < len(df):
        strata = df["2_way_label"].astype(str)
        if "subreddit" in df.columns:
            combo = df["2_way_label"].astype(str) + "__" + df["subreddit"].fillna("unknown").astype(str)
            counts = combo.value_counts()
            strata = combo.where(combo.map(counts) >= 5, df["2_way_label"].astype(str) + "__other")
            final_counts = strata.value_counts()
            if (final_counts < 2).any():
                # Merge any singleton stratum into the largest stratum of the same class
                for lbl in strata[strata.map(final_counts) < 2].index:
                    cls_val = str(df.loc[lbl, "2_way_label"])
                    same_cls = strata[df["2_way_label"].astype(str) == cls_val]
                    largest = same_cls.value_counts().idxmax()
                    strata.loc[lbl] = largest
                if (strata.value_counts() < 2).any():
                    strata = df["2_way_label"].astype(str)

        sampled_df, _ = train_test_split(
            df,
            train_size=limit,
            random_state=seed,
            stratify=strata,
        )
        df = sampled_df.reset_index(drop=True)

    return df
