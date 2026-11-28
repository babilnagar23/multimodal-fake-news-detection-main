"""Prepare validated datasets and download multimodal images for train/val/test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.constants import RANDOM_SEED, RESULTS_DIR, TEST_CSV, TRAIN_CSV, VAL_CSV
from src.data.image_download import download_split_images
from src.data.prepare_data import prepare_eligible_records
from src.data.validate_data import validate_all_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate data and download multimodal images.")
    parser.add_argument("--train-limit", type=int, default=8000, help="Stratified train sample cap (0 for all).")
    parser.add_argument("--val-limit", type=int, default=4000, help="Stratified val sample cap (0 for all).")
    parser.add_argument("--test-limit", type=int, default=4000, help="Stratified test sample cap (0 for all).")
    parser.add_argument("--workers", type=int, default=24, help="Concurrent download workers.")
    args = parser.parse_args()

    print("Validating raw train/validation/test CSV splits...")
    audit = validate_all_splits(save_report=True)
    print("ID overlaps:", audit["id_overlaps"])

    splits_spec = [
        ("train", TRAIN_CSV, args.train_limit or None),
        ("validation", VAL_CSV, args.val_limit or None),
        ("test", TEST_CSV, args.test_limit or None),
    ]

    reports = {}
    for name, csv_path, limit in splits_spec:
        raw_stats = audit["splits"][name]
        prepared = prepare_eligible_records(csv_path, limit=limit, seed=RANDOM_SEED)
        print(f"[{name}] Prepared {len(prepared)} eligible records (limit={limit}). Downloading images...")
        _, rep = download_split_images(
            prepared,
            split_name=name,
            original_split_rows=raw_stats["rows"],
            available_url_rows=raw_stats["available_image_urls"],
            max_workers=args.workers,
        )
        reports[name] = rep
        print(
            f"[{name}] Valid images: {rep['valid_images_total']} | "
            f"Invalid: {rep['invalid_images']} | Failed: {rep['failed_downloads']} | "
            f"Classes: {rep['final_class_distribution']}"
        )

    out_path = RESULTS_DIR / "image_download_report.json"
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("Saved image download report to", out_path)


if __name__ == "__main__":
    main()
