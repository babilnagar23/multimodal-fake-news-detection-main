"""Automated tests for dataset validation, leakage checks, and ID alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.constants import DATA_PROCESSED_DIR, FEATURES_DIR, TEST_CSV, TRAIN_CSV, VAL_CSV
from src.data.prepare_data import prepare_eligible_records
from src.data.validate_data import summarize_split, validate_all_splits


def test_raw_csv_splits_load_and_have_valid_labels():
    for path in (TRAIN_CSV, VAL_CSV, TEST_CSV):
        assert path.is_file(), f"Missing dataset file: {path}"
        df = pd.read_csv(path)
        assert len(df) > 0
        assert set(df["2_way_label"].unique()) == {0, 1}


def test_fakeddit_label_convention_matches_6_way_label():
    """Verify Fakeddit 2_way_label convention: 0=Fake, 1=Real (6_way_label==0)."""
    for path in (VAL_CSV, TEST_CSV):
        df = pd.read_csv(path)
        real_rows = df[df["2_way_label"] == 1]
        fake_rows = df[df["2_way_label"] == 0]
        assert set(real_rows["6_way_label"].unique()) == {0}
        assert 0 not in set(fake_rows["6_way_label"].unique())


def test_no_id_overlap_across_splits_and_audit_fields():
    audit = validate_all_splits(save_report=False)
    assert audit["id_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    for split_name in ("train", "validation", "test"):
        s = audit["splits"][split_name]
        assert s["duplicate_ids"] == 0
        assert s["missing_domain_by_label"]["1"] == 0
        assert s["missing_domain_by_label"]["0"] > 0
        assert sum(s["label_distribution"].values()) == s["rows"]


def test_prepare_eligible_records_deduplicates_and_stratifies(tmp_path):
    sample = pd.DataFrame({
        "id": ["a", "a", "b", "c", "d", "e", "f", "g"],
        "clean_title": ["t1", "t1", "t2", "t3", "t4", "t5", "t6", "t7"],
        "image_url": ["http://x/1.jpg"] * 7 + [None],
        "subreddit": ["s0", "s0", "s0", "s0", "s1", "s1", "s1", "s1"],
        "2_way_label": [0, 0, 0, 0, 1, 1, 1, 1],
    })
    csv_file = tmp_path / "mini.csv"
    sample.to_csv(csv_file, index=False)
    res = prepare_eligible_records(csv_file, limit=4, seed=42)
    assert len(res) == 4
    assert res["id"].nunique() == 4
    assert set(res["2_way_label"].unique()) == {0, 1}


def test_multimodal_manifests_and_feature_ids_align():
    for split in ("train", "validation", "test"):
        csv_path = DATA_PROCESSED_DIR / f"multimodal_{split}.csv"
        ids_path = FEATURES_DIR / f"{split}_ids.npy"
        lbl_path = FEATURES_DIR / f"{split}_labels.npy"
        if not csv_path.is_file() or not ids_path.is_file():
            pytest.skip(f"Prepared multimodal artifacts not yet generated for {split}")
        df = pd.read_csv(csv_path)
        ids = np.load(ids_path, allow_pickle=True).astype(str)
        labels = np.load(lbl_path)
        assert np.array_equal(df["id"].astype(str).to_numpy(), ids)
        assert np.array_equal(df["2_way_label"].to_numpy(dtype=np.int64), labels)
