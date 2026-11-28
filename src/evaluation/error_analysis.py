"""False-positive, false-negative, and subgroup error analysis."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.constants import LABEL_FAKE, LABEL_REAL
from src.inference.preprocessing import categorize_domain


def run_error_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    similarity: np.ndarray | None = None,
) -> Dict[str, object]:
    """Analyze false positives (Real->Fake) and false negatives (Fake->Real) across subgroups."""
    work = df.copy().reset_index(drop=True)
    y_true = np.asarray(y_true, dtype=int)
    p_fake = np.asarray(probs[:, LABEL_FAKE], dtype=float)
    y_pred = np.where(probs[:, LABEL_REAL] >= 0.5, LABEL_REAL, LABEL_FAKE)

    work["y_true"] = y_true
    work["y_pred"] = y_pred
    work["prob_fake"] = p_fake
    work["confidence"] = np.maximum(p_fake, 1.0 - p_fake)
    work["is_correct"] = y_true == y_pred
    # False positive = Real news (1) predicted as Fake (0)
    work["is_false_positive"] = (y_true == LABEL_REAL) & (y_pred == LABEL_FAKE)
    # False negative = Fake news (0) predicted as Real (1)
    work["is_false_negative"] = (y_true == LABEL_FAKE) & (y_pred == LABEL_REAL)

    work["word_count"] = work["clean_title"].fillna("").astype(str).str.split().str.len()
    work["text_len_bin"] = pd.cut(
        work["word_count"],
        bins=[-1, 4, 8, 14, 1000],
        labels=["<=4 words", "5-8 words", "9-14 words", "15+ words"],
    ).astype(str)

    if "domain" in work.columns:
        work["domain_category"] = work["domain"].apply(categorize_domain)
        work["missing_domain"] = work["domain"].isna()
    else:
        work["domain_category"] = "Unknown"
        work["missing_domain"] = True

    work["conf_bin"] = pd.cut(
        work["confidence"],
        bins=[0.49, 0.65, 0.80, 0.95, 1.01],
        labels=["0.50-0.65 (Uncertain)", "0.65-0.80", "0.80-0.95", "0.95-1.00"],
    ).astype(str)

    if similarity is not None:
        sim_vals = np.asarray(similarity).reshape(-1)
        work["clip_similarity"] = sim_vals
        work["sim_bin"] = pd.qcut(
            sim_vals, q=3, labels=["Low sim", "Mid sim", "High sim"], duplicates="drop"
        ).astype(str)

    def _group_stats(col: str) -> dict:
        out = {}
        for key, grp in work.groupby(col, dropna=False):
            out[str(key)] = {
                "count": int(len(grp)),
                "accuracy": round(float(grp["is_correct"].mean()), 4),
                "fp_real_as_fake": int(grp["is_false_positive"].sum()),
                "fn_fake_as_real": int(grp["is_false_negative"].sum()),
                "mean_confidence": round(float(grp["confidence"].mean()), 4),
            }
        return out

    subgroups = {
        "by_text_length": _group_stats("text_len_bin"),
        "by_domain_category": _group_stats("domain_category"),
        "by_missing_domain": _group_stats("missing_domain"),
        "by_confidence_bin": _group_stats("conf_bin"),
    }
    if "subreddit" in work.columns:
        subgroups["by_subreddit"] = _group_stats("subreddit")
    if "sim_bin" in work.columns:
        subgroups["by_clip_similarity"] = _group_stats("sim_bin")

    fp_examples = (
        work[work["is_false_positive"]]
        .sort_values("prob_fake", ascending=False)
        .head(10)[["id", "clean_title", "domain_category", "prob_fake"] + (["subreddit"] if "subreddit" in work.columns else [])]
        .to_dict("records")
    )
    fn_examples = (
        work[work["is_false_negative"]]
        .sort_values("prob_fake", ascending=True)
        .head(10)[["id", "clean_title", "domain_category", "prob_fake"] + (["subreddit"] if "subreddit" in work.columns else [])]
        .to_dict("records")
    )

    return {
        "total": int(len(work)),
        "false_positives_real_as_fake": int(work["is_false_positive"].sum()),
        "false_negatives_fake_as_real": int(work["is_false_negative"].sum()),
        "subgroups": subgroups,
        "top_false_positives": fp_examples,
        "top_false_negatives": fn_examples,
    }
