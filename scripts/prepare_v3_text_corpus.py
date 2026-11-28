"""Prepare cleaned, deduplicated multi-source news & fact-check corpus (GonzaloA + LIAR2 + COVID)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from huggingface_hub import hf_hub_download

from src.constants import DATA_PROCESSED_DIR
from src.inference.preprocessing import normalize_text


TAG_PATTERN = re.compile(
    r"(\[(?:video|image|audio|watch)\]|(?:\((?:video|image|reuters)\))|\s*[-:]\s*reuters(?:/ipsos)?\b)",
    re.IGNORECASE,
)
URL_HASHTAG_PATTERN = re.compile(r"(https?://\S+|#\w+)")


def clean_external_headline(title: object) -> str:
    txt = normalize_text(title)
    txt = TAG_PATTERN.sub("", txt)
    txt = URL_HASHTAG_PATTERN.sub("", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" -:|")
    return txt


def _load_gonzalo() -> dict[str, pd.DataFrame]:
    out = {}
    for split in ("train", "validation", "test"):
        p = hf_hub_download("GonzaloA/fake_news", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
        df = pd.read_parquet(p)[["title", "label"]].copy()
        df["headline"] = df["title"].apply(clean_external_headline)
        df["2_way_label"] = df["label"].astype(int)
        df["source"] = "gonzalo"
        out[split] = df[["headline", "2_way_label", "source"]]
    return out


def _load_liar2() -> dict[str, pd.DataFrame]:
    # LIAR2 labels: 0=pants-fire, 1=false, 2=barely-true, 3=half-true, 4=mostly-true, 5=true
    # Use unambiguous Fake ({0, 1} -> 0) vs Real ({4, 5} -> 1)
    out = {}
    for split, fname in (("train", "train.csv"), ("validation", "valid.csv"), ("test", "test.csv")):
        p = hf_hub_download("chengxuphd/liar2", fname, repo_type="dataset")
        df = pd.read_csv(p)[["statement", "label"]].copy()
        df = df[df["label"].isin([0, 1, 4, 5])].copy()
        df["headline"] = df["statement"].apply(clean_external_headline)
        df["2_way_label"] = df["label"].apply(lambda x: 0 if x in (0, 1) else 1).astype(int)
        df["source"] = "liar2"
        out[split] = df[["headline", "2_way_label", "source"]]
    return out


def _load_covid() -> dict[str, pd.DataFrame]:
    out = {}
    for split, fname in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        p = hf_hub_download("nanyy1025/covid_fake_news", fname, repo_type="dataset")
        df = pd.read_csv(p)[["tweet", "label"]].copy()
        df["headline"] = df["tweet"].apply(clean_external_headline)
        df["2_way_label"] = df["label"].apply(lambda x: 1 if str(x).strip().lower() == "real" else 0).astype(int)
        df["source"] = "covid"
        out[split] = df[["headline", "2_way_label", "source"]]
    return out


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sources = [_load_gonzalo(), _load_liar2(), _load_covid()]

    combined = {}
    for split in ("train", "validation", "test"):
        df = pd.concat([src[split] for src in sources], ignore_index=True)
        df = df[df["headline"].str.len() >= 12].copy()
        df["norm_key"] = df["headline"].str.lower()
        df = df.drop_duplicates(subset=["norm_key"]).reset_index(drop=True)
        combined[split] = df

    # Strictly prevent any text overlap from train into validation/test
    train_keys = set(combined["train"]["norm_key"])
    combined["validation"] = combined["validation"][~combined["validation"]["norm_key"].isin(train_keys)].reset_index(drop=True)
    val_keys = set(combined["validation"]["norm_key"])
    combined["test"] = combined["test"][
        (~combined["test"]["norm_key"].isin(train_keys)) & (~combined["test"]["norm_key"].isin(val_keys))
    ].reset_index(drop=True)

    for split, df in combined.items():
        out_path = DATA_PROCESSED_DIR / f"external_news_{split}.csv"
        df[["headline", "2_way_label", "source"]].to_csv(out_path, index=False)
        print(
            f"[external_news_{split}] rows={len(df)}, "
            f"labels={df['2_way_label'].value_counts().to_dict()}, "
            f"sources={df['source'].value_counts().to_dict()}"
        )


if __name__ == "__main__":
    main()
