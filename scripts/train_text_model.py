"""Train and validate fine-tuned DistilBERT headline encoder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.constants import DISTILBERT_FINETUNED_DIR, MAX_TEXT_LENGTH, RANDOM_SEED, TRAIN_CSV, VAL_CSV
from src.models.text_encoder import finetune_distilbert


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on train_20k headlines.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=MAX_TEXT_LENGTH)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap (0 = all).")
    args = parser.parse_args()

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    if args.max_train_samples > 0 and args.max_train_samples < len(train_df):
        train_df = train_df.sample(n=args.max_train_samples, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"Fine-tuning DistilBERT on {len(train_df)} train rows, evaluating on {len(val_df)} val rows...")
    summary = finetune_distilbert(
        train_texts=train_df["clean_title"].tolist(),
        train_labels=train_df["2_way_label"].astype(int).tolist(),
        val_texts=val_df["clean_title"].tolist(),
        val_labels=val_df["2_way_label"].astype(int).tolist(),
        output_dir=DISTILBERT_FINETUNED_DIR,
        max_length=args.max_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=RANDOM_SEED,
    )
    print("DistilBERT fine-tuning complete:", summary["best_val_macro_f1"])


if __name__ == "__main__":
    main()
