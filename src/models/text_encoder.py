"""Unified Transformer text encoder (RoBERTa / DistilBERT) and multi-source fine-tuning."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.constants import (
    DISTILBERT_BASE_NAME,
    DISTILBERT_FINETUNED_DIR,
    MAX_TEXT_LENGTH,
    RANDOM_SEED,
    TEXT_EMBEDDING_DIM,
    TEXT_LOGITS_DIM,
)
from src.inference.preprocessing import normalize_text


def _load_from_pretrained_local_first(cls, model_name_or_path: str, **kwargs):
    """Prefer local cache/directory to avoid network stalls during inference."""
    path = Path(model_name_or_path)
    if path.exists():
        return cls.from_pretrained(str(path), local_files_only=True, **kwargs)
    try:
        return cls.from_pretrained(model_name_or_path, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(model_name_or_path, **kwargs)


class TextEncoder:
    """Transformer CLS encoder (plus optional sequence-head logits) shared across train & inference."""

    def __init__(
        self,
        model_name_or_path: str | Path = DISTILBERT_BASE_NAME,
        max_length: int = MAX_TEXT_LENGTH,
        device: Optional[torch.device] = None,
        with_classifier_head: bool = False,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.max_length = int(max_length)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.with_classifier_head = bool(with_classifier_head)

        self.tokenizer = _load_from_pretrained_local_first(AutoTokenizer, self.model_name_or_path)
        if self.with_classifier_head:
            self.model = _load_from_pretrained_local_first(
                AutoModelForSequenceClassification,
                self.model_name_or_path,
                output_hidden_states=True,
            ).to(self.device)
        else:
            self.model = _load_from_pretrained_local_first(AutoModel, self.model_name_or_path).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def encode(self, texts: Sequence[object], batch_size: int = 64) -> np.ndarray:
        """Extract 768-dim CLS representations with length-sorted dynamic batching."""
        embs, _ = self.encode_with_logits(texts, batch_size=batch_size)
        return embs

    def encode_with_logits(
        self, texts: Sequence[object], batch_size: int = 64
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract (N, 768) CLS embeddings and optional (N, 2) classifier logits."""
        cleaned = [normalize_text(t) for t in texts]
        n = len(cleaned)
        if n == 0:
            empty_emb = np.empty((0, TEXT_EMBEDDING_DIM), dtype=np.float32)
            empty_log = np.empty((0, TEXT_LOGITS_DIM), dtype=np.float32) if self.with_classifier_head else None
            return empty_emb, empty_log

        order = sorted(range(n), key=lambda idx: len(cleaned[idx])) if n > 1 else [0]
        result = np.empty((n, TEXT_EMBEDDING_DIM), dtype=np.float32)
        logits_out = np.empty((n, TEXT_LOGITS_DIM), dtype=np.float32) if self.with_classifier_head else None

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch_indices = order[start : start + batch_size]
                batch_texts = [cleaned[i] for i in batch_indices]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self.model(**encoded)
                if self.with_classifier_head:
                    cls_vecs = outputs.hidden_states[-1][:, 0, :].cpu().numpy().astype(np.float32)
                    batch_logits = outputs.logits.cpu().numpy().astype(np.float32)
                    for local_idx, orig_idx in enumerate(batch_indices):
                        result[orig_idx] = cls_vecs[local_idx]
                        logits_out[orig_idx] = batch_logits[local_idx]
                else:
                    cls_vecs = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
                    for local_idx, orig_idx in enumerate(batch_indices):
                        result[orig_idx] = cls_vecs[local_idx]

        return result, logits_out


class _HeadlineDataset(Dataset):
    def __init__(self, encodings: list[dict], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = dict(self.encodings[idx])
        item["labels"] = self.labels[idx]
        return item


def _evaluate_seq_classifier(model, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    total_loss = 0.0
    total_count = 0

    with torch.inference_mode():
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs, labels=labels)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=-1)

            bs = len(labels)
            total_loss += float(outputs.loss.item()) * bs
            total_count += bs
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_preds)
    y_prob = np.asarray(all_probs)
    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "f1_fake": float(f1_score(y_true, y_pred, pos_label=0)),
        "f1_real": float(f1_score(y_true, y_pred, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def finetune_text_classifier(
    train_texts: Sequence[object],
    train_labels: Sequence[int],
    val_texts: Sequence[object],
    val_labels: Sequence[int],
    output_dir: Path = DISTILBERT_FINETUNED_DIR,
    base_model: str = DISTILBERT_BASE_NAME,
    max_length: int = MAX_TEXT_LENGTH,
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = RANDOM_SEED,
    extra_val_sets: Optional[dict[str, tuple[Sequence[object], Sequence[int]]]] = None,
    init_from: Optional[str | Path] = None,
) -> dict:
    """Fine-tune a sequence classifier on headlines and save best checkpoint by validation macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(os.cpu_count() or 8)

    load_source = str(init_from) if init_from is not None else base_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = _load_from_pretrained_local_first(AutoTokenizer, load_source)
    model = _load_from_pretrained_local_first(
        AutoModelForSequenceClassification,
        load_source,
        num_labels=2,
        id2label={0: "Fake", 1: "Real"},
        label2id={"Fake": 0, "Real": 1},
    ).to(device)

    cleaned_train = [normalize_text(t) for t in train_texts]
    cleaned_val = [normalize_text(t) for t in val_texts]

    train_enc_raw = tokenizer(cleaned_train, truncation=True, max_length=max_length)
    val_enc_raw = tokenizer(cleaned_val, truncation=True, max_length=max_length)

    train_items = [
        {
            "input_ids": train_enc_raw["input_ids"][i],
            "attention_mask": train_enc_raw["attention_mask"][i],
            "labels": int(train_labels[i]),
        }
        for i in range(len(cleaned_train))
    ]
    val_items = [
        {
            "input_ids": val_enc_raw["input_ids"][i],
            "attention_mask": val_enc_raw["attention_mask"][i],
            "labels": int(val_labels[i]),
        }
        for i in range(len(cleaned_val))
    ]
    val_items.sort(key=lambda d: len(d["input_ids"]))

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    extra_loaders: dict[str, DataLoader] = {}
    if extra_val_sets:
        for ename, (etexts, elabels) in extra_val_sets.items():
            eclean = [normalize_text(t) for t in etexts]
            eenc = tokenizer(eclean, truncation=True, max_length=max_length)
            eitems = [
                {"input_ids": eenc["input_ids"][i], "attention_mask": eenc["attention_mask"][i], "labels": int(elabels[i])}
                for i in range(len(eclean))
            ]
            eitems.sort(key=lambda d: len(d["input_ids"]))
            eds = _HeadlineDataset(
                [{"input_ids": d["input_ids"], "attention_mask": d["attention_mask"]} for d in eitems],
                [d["labels"] for d in eitems],
            )
            extra_loaders[ename] = DataLoader(eds, batch_size=64, shuffle=False, collate_fn=collator)

    rng = np.random.default_rng(seed)
    lengths = np.array([len(item["input_ids"]) for item in train_items])
    noisy_lengths = lengths + rng.uniform(0, 4.0, size=len(lengths))
    sorted_indices = np.argsort(noisy_lengths).tolist()
    batches = [sorted_indices[i : i + batch_size] for i in range(0, len(sorted_indices), batch_size)]

    def _iter_train_batches():
        order = rng.permutation(len(batches))
        for b_idx in order:
            yield collator([train_items[i] for i in batches[b_idx]])

    val_ds = _HeadlineDataset(
        [{"input_ids": d["input_ids"], "attention_mask": d["attention_mask"]} for d in val_items],
        [d["labels"] for d in val_items],
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collator)

    no_decay = {"bias", "LayerNorm.weight"}
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=learning_rate)
    num_batches = len(batches)
    total_steps = num_batches * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    history = []
    start_ts = time.time()

    def _write_summary() -> dict:
        summary = {
            "base_model": base_model,
            "output_dir": str(output_dir),
            "max_length": max_length,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "train_samples": len(cleaned_train),
            "val_samples": len(cleaned_val),
            "best_selection_score": best_score,
            "training_minutes": round((time.time() - start_ts) / 60.0, 2),
            "history": history,
        }
        (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if init_from is not None:
        base_metrics = _evaluate_seq_classifier(model, val_loader, device)
        base_metrics["epoch"] = 0
        base_metrics["train_loss"] = None
        base_extra = {}
        for ename, eloader in extra_loaders.items():
            base_extra[ename] = _evaluate_seq_classifier(model, eloader, device)
        if base_extra:
            base_metrics["extra_val"] = base_extra
        best_score = base_metrics["macro_f1"]
        if "real_news_val" in base_extra:
            best_score = 0.65 * base_metrics["macro_f1"] + 0.35 * base_extra["real_news_val"]["macro_f1"]
        history.append(base_metrics)
        print(
            f"[{base_model}] Initial baseline val_macro_f1={base_metrics['macro_f1']:.4f} "
            f"extra={ {k: round(v['macro_f1'], 4) for k, v in base_extra.items()} } sel={best_score:.4f}",
            flush=True,
        )
        if Path(init_from).resolve() != output_dir.resolve():
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        _write_summary()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_start = time.time()
        for step, batch in enumerate(_iter_train_batches(), start=1):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            optimizer.zero_grad()
            outputs = model(**inputs, labels=labels)
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(outputs.loss.item())
            if step % 150 == 0 or step == num_batches:
                elapsed = time.time() - ep_start
                print(
                    f"[{base_model}] Epoch {epoch}/{epochs} Step {step}/{num_batches} "
                    f"avg_loss={ep_loss/step:.4f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

        val_metrics = _evaluate_seq_classifier(model, val_loader, device)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss"] = ep_loss / max(num_batches, 1)
        extra_res = {}
        for ename, eloader in extra_loaders.items():
            extra_res[ename] = _evaluate_seq_classifier(model, eloader, device)
        if extra_res:
            val_metrics["extra_val"] = extra_res

        # Combined selection score if extra real-news validation exists
        sel_score = val_metrics["macro_f1"]
        if "real_news_val" in extra_res:
            sel_score = 0.65 * val_metrics["macro_f1"] + 0.35 * extra_res["real_news_val"]["macro_f1"]

        history.append(val_metrics)
        print(f"[{base_model}] Epoch {epoch} val_macro_f1={val_metrics['macro_f1']:.4f} extra={ {k: round(v['macro_f1'], 4) for k, v in extra_res.items()} }", flush=True)

        if sel_score > best_score:
            best_score = sel_score
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        _write_summary()

    return _write_summary()


# Backward-compatible alias
finetune_distilbert = finetune_text_classifier
