"""Unified CLIP image + text encoder and cross-modal similarity extractor."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.constants import CLIP_EMBEDDING_DIM, CLIP_MAX_TEXT_LENGTH, CLIP_MODEL_NAME
from src.inference.preprocessing import normalize_text, validate_and_open_image
from src.models.text_encoder import _load_from_pretrained_local_first


class ClipMultimodalEncoder:
    """Extracts L2-normalized 512-dim CLIP image/text embeddings and cosine similarity."""

    def __init__(
        self,
        model_name: str = CLIP_MODEL_NAME,
        max_text_length: int = CLIP_MAX_TEXT_LENGTH,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_name = str(model_name)
        self.max_text_length = int(max_text_length)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = _load_from_pretrained_local_first(CLIPProcessor, self.model_name)
        self.model = _load_from_pretrained_local_first(CLIPModel, self.model_name).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_images(
        self,
        images: Sequence[Union[str, Path, bytes, Image.Image]],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract (N, 512) L2-normalized CLIP visual features."""
        n = len(images)
        if n == 0:
            return np.empty((0, CLIP_EMBEDDING_DIM), dtype=np.float32)

        all_vecs = []
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch_imgs = [validate_and_open_image(img) for img in images[start : start + batch_size]]
                inputs = self.processor(images=batch_imgs, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(self.device)
                vision_out = self.model.vision_model(pixel_values=pixel_values)
                feats = self.model.visual_projection(vision_out.pooler_output)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                all_vecs.append(feats.cpu().numpy().astype(np.float32))

        return np.concatenate(all_vecs, axis=0)

    def encode_texts(self, texts: Sequence[object], batch_size: int = 64) -> np.ndarray:
        """Extract (N, 512) L2-normalized CLIP text embeddings."""
        cleaned = [normalize_text(t) for t in texts]
        n = len(cleaned)
        if n == 0:
            return np.empty((0, CLIP_EMBEDDING_DIM), dtype=np.float32)

        all_vecs = []
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch_texts = cleaned[start : start + batch_size]
                inputs = self.processor(
                    text=batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_text_length,
                    return_tensors="pt",
                )
                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)
                text_out = self.model.text_model(input_ids=input_ids, attention_mask=attention_mask)
                feats = self.model.text_projection(text_out.pooler_output)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                all_vecs.append(feats.cpu().numpy().astype(np.float32))

        return np.concatenate(all_vecs, axis=0)

    @staticmethod
    def cosine_similarity(image_embeddings: np.ndarray, text_embeddings: np.ndarray) -> np.ndarray:
        """Compute pairwise cosine similarity between L2-normalized image and text vectors."""
        if len(image_embeddings) != len(text_embeddings):
            raise ValueError(
                f"Mismatched lengths for similarity: {len(image_embeddings)} vs {len(text_embeddings)}"
            )
        if len(image_embeddings) == 0:
            return np.empty((0, 1), dtype=np.float32)
        img_norm = image_embeddings / np.clip(
            np.linalg.norm(image_embeddings, axis=1, keepdims=True), 1e-12, None
        )
        txt_norm = text_embeddings / np.clip(
            np.linalg.norm(text_embeddings, axis=1, keepdims=True), 1e-12, None
        )
        sim = np.sum(img_norm * txt_norm, axis=1, keepdims=True).astype(np.float32)
        return np.clip(sim, -1.0, 1.0)
