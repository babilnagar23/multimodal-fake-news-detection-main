"""Automated tests for text/CLIP feature extraction dimensions, norms, and batch consistency."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.constants import (
    CLIP_EMBEDDING_DIM,
    CROSS_MODAL_DIM,
    DISTILBERT_BASE_NAME,
    NLI_FEATURE_DIM,
    ROBERTA_FINETUNED_DIR,
    TEXT_EMBEDDING_DIM,
)
from src.models.fusion_model import assemble_features
from src.models.image_encoder import ClipMultimodalEncoder
from src.models.neural_fusion import compute_cross_modal_features
from src.models.nli_encoder import NliPlausibilityEncoder
from src.models.text_encoder import TextEncoder


@pytest.fixture(scope="module")
def encoders():
    return TextEncoder(DISTILBERT_BASE_NAME), ClipMultimodalEncoder()


def test_text_encoder_dims_finiteness_and_batch_consistency(encoders):
    text_enc, _ = encoders
    texts = [
        "Scientists discover water beneath Martian glacier",
        "Short headline",
        "Another headline with unicode café and numbers 2026",
    ]
    batch_emb = text_enc.encode(texts, batch_size=2)
    assert batch_emb.shape == (3, TEXT_EMBEDDING_DIM)
    assert np.all(np.isfinite(batch_emb))

    single_embs = np.vstack([text_enc.encode([t], batch_size=1) for t in texts])
    assert np.allclose(batch_emb, single_embs, atol=1e-4)


def test_clip_encoder_dims_normalization_and_similarity(encoders):
    _, clip_enc = encoders
    imgs = [
        Image.new("RGB", (224, 224), (200, 40, 40)),
        Image.new("RGB", (180, 120), (40, 120, 200)),
    ]
    texts = ["a solid red image", "a blue ocean sky"]

    img_emb = clip_enc.encode_images(imgs, batch_size=2)
    txt_emb = clip_enc.encode_texts(texts, batch_size=2)
    sim = clip_enc.cosine_similarity(img_emb, txt_emb)

    assert img_emb.shape == (2, CLIP_EMBEDDING_DIM)
    assert txt_emb.shape == (2, CLIP_EMBEDDING_DIM)
    assert sim.shape == (2, 1)
    assert np.all(np.isfinite(img_emb))
    assert np.all(np.isfinite(txt_emb))
    assert np.all(np.isfinite(sim))
    assert np.allclose(np.linalg.norm(img_emb, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(txt_emb, axis=1), 1.0, atol=1e-4)
    assert np.all((sim >= -1.0) & (sim <= 1.0))

    # Single vs batch consistency
    single_img = clip_enc.encode_images([imgs[0]], batch_size=1)
    assert np.allclose(img_emb[:1], single_img, atol=1e-4)


def test_assemble_features_order_and_validation():
    t = np.ones((2, 768), dtype=np.float32)
    im = np.full((2, 512), 2.0, dtype=np.float32)
    sim = np.full((2, 1), 0.5, dtype=np.float32)

    mat = assemble_features(["text", "image", "similarity"], text_features=t, image_features=im, similarity_features=sim)
    assert mat.shape == (2, 1281)
    assert np.all(mat[:, :768] == 1.0)
    assert np.all(mat[:, 768:1280] == 2.0)
    assert np.all(mat[:, 1280:] == 0.5)

    with pytest.raises(ValueError):
        assemble_features(["text", "image"], text_features=np.ones((2, 10)), image_features=im)


def test_nli_plausibility_and_cross_modal_dims():
    nli = NliPlausibilityEncoder()
    texts = [
        "Federal Reserve holds benchmark interest rate steady",
        "Aliens control the United Nations using mind-reading dolphins",
    ]
    nli_batch = nli.encode(texts, batch_size=2)
    assert nli_batch.shape == (2, NLI_FEATURE_DIM)
    assert np.all(np.isfinite(nli_batch))
    # First headline (credible) should score higher factual margin than second (absurd)
    assert nli_batch[0, 9] > nli_batch[1, 9]

    single = np.vstack([nli.encode([t], batch_size=1) for t in texts])
    assert np.allclose(nli_batch, single, atol=1e-4)

    img = np.ones((2, CLIP_EMBEDDING_DIM), dtype=np.float32) / np.sqrt(CLIP_EMBEDDING_DIM)
    txt = np.ones((2, CLIP_EMBEDDING_DIM), dtype=np.float32) / np.sqrt(CLIP_EMBEDDING_DIM)
    xm = compute_cross_modal_features(img, txt)
    assert xm.shape == (2, CROSS_MODAL_DIM)
    assert np.all(np.isfinite(xm))
    assert np.allclose(xm[:, -1], 1.0, atol=1e-5)

    if ROBERTA_FINETUNED_DIR.is_dir():
        rob = TextEncoder(ROBERTA_FINETUNED_DIR, with_classifier_head=True)
        cls_emb, logits = rob.encode_with_logits(texts, batch_size=2)
        assert cls_emb.shape == (2, TEXT_EMBEDDING_DIM)
        assert logits.shape == (2, 2)
        assert np.all(np.isfinite(cls_emb)) and np.all(np.isfinite(logits))
