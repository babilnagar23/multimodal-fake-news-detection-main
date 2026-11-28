"""Dataset validation, leakage checks, and domain-bias auditing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd

from src.constants import RESULTS_DIR, TEST_CSV, TRAIN_CSV, VAL_CSV
from src.inference.preprocessing import categorize_domain, normalize_text


def summarize_split(df: pd.DataFrame, name: str) -> dict:
    """Compute structural, class, missing-domain, and URL stats for one split."""
    if "id" not in df.columns or "2_way_label" not in df.columns:
        raise ValueError(f"Dataset {name} missing required 'id' or '2_way_label' columns.")

    labels = sorted(df["2_way_label"].dropna().astype(int).unique().tolist())
    if not set(labels).issubset({0, 1}):
        raise ValueError(f"Dataset {name} contains invalid 2_way_label values: {labels}")

    duplicate_ids = int(df["id"].astype(str).duplicated().sum())
    missing_domain_by_label = {
        str(int(lbl)): int(((df["domain"].isna()) & (df["2_way_label"] == lbl)).sum())
        for lbl in [0, 1]
    }
    available_domain_by_label = {
        str(int(lbl)): int(((df["domain"].notna()) & (df["2_way_label"] == lbl)).sum())
        for lbl in [0, 1]
    }

    domain_cat = df["domain"].apply(categorize_domain)
    cat_crosstab = {
        cat: {
            str(int(lbl)): int(((domain_cat == cat) & (df["2_way_label"] == lbl)).sum())
            for lbl in [0, 1]
        }
        for cat in sorted(domain_cat.unique())
    }

    titles = df["clean_title"].apply(normalize_text)
    empty_titles = int((titles == "").sum())

    return {
        "name": name,
        "rows": int(len(df)),
        "unique_ids": int(df["id"].astype(str).nunique()),
        "duplicate_ids": duplicate_ids,
        "label_distribution": {str(int(k)): int(v) for k, v in df["2_way_label"].value_counts().sort_index().items()},
        "missing_image_urls": int(df["image_url"].isna().sum()) if "image_url" in df.columns else 0,
        "available_image_urls": int(df["image_url"].notna().sum()) if "image_url" in df.columns else 0,
        "empty_clean_titles": empty_titles,
        "missing_domain_total": int(df["domain"].isna().sum()) if "domain" in df.columns else int(len(df)),
        "missing_domain_by_label": missing_domain_by_label,
        "available_domain_by_label": available_domain_by_label,
        "domain_category_by_label": cat_crosstab,
    }


def validate_all_splits(
    train_path: Path = TRAIN_CSV,
    val_path: Path = VAL_CSV,
    test_path: Path = TEST_CSV,
    save_report: bool = True,
) -> Dict[str, object]:
    """Load and validate train, validation, and test datasets without leaking labels."""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    train_ids = set(train_df["id"].astype(str))
    val_ids = set(val_df["id"].astype(str))
    test_ids = set(test_df["id"].astype(str))

    overlaps = {
        "train_val": len(train_ids & val_ids),
        "train_test": len(train_ids & test_ids),
        "val_test": len(val_ids & test_ids),
    }
    if any(v > 0 for v in overlaps.values()):
        raise ValueError(f"ID overlap detected across splits: {overlaps}")

    report = {
        "splits": {
            "train": summarize_split(train_df, "train"),
            "validation": summarize_split(val_df, "validation"),
            "test": summarize_split(test_df, "test"),
        },
        "id_overlaps": overlaps,
    }

    if save_report:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / "data_audit.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
