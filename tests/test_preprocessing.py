"""Automated tests for text, domain, and image preprocessing."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.constants import DOMAIN_CATEGORIES
from src.inference.preprocessing import (
    EmptyTextError,
    InvalidImageError,
    categorize_domain,
    encode_domain_features,
    normalize_domain,
    normalize_text,
    validate_and_open_image,
    validate_headline_text,
)


def test_text_normalization_edge_cases():
    assert normalize_text("") == ""
    assert normalize_text("   \t\n  ") == ""
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""
    assert normalize_text(12345) == "12345"
    assert normalize_text("  Hello   \n  world!  ") == "Hello world!"
    # Unicode normalization (fullwidth / accented / emoji)
    uni = normalize_text("Ｆａｋｅ  News\u00a0Café 🔎")
    assert uni == "Fake News Café 🔎"
    # Very long input truncation
    long_txt = "word " * 5000
    assert len(normalize_text(long_txt, max_chars=500)) == 500
    # PhotoshopBattles prefix stripping
    assert normalize_text("PsBattle: Happy golden retriever") == "Happy golden retriever"
    assert normalize_text("  ps battle: Cat sitting on laptop") == "Cat sitting on laptop"


def test_validate_headline_text_rejects_empty():
    with pytest.raises(EmptyTextError):
        validate_headline_text("")
    with pytest.raises(EmptyTextError):
        validate_headline_text("   \n\t ")
    with pytest.raises(EmptyTextError):
        validate_headline_text(None)
    assert validate_headline_text("Scientists confirm discovery") == "Scientists confirm discovery"


@pytest.mark.parametrize(
    "raw_domain,expected_host,expected_cat",
    [
        ("", "", "Unknown"),
        ("   ", "", "Unknown"),
        (None, "", "Unknown"),
        (float("nan"), "", "Unknown"),
        ("bbc.com", "bbc.com", "News Publisher"),
        ("https://www.BBC.com/news/world-12345?ref=home", "bbc.com", "News Publisher"),
        ("HTTP://WWW.NYTIMES.COM:443/2026/11/story.html#top", "nytimes.com", "News Publisher"),
        ("https://i.redd.it/abc123.jpg", "i.redd.it", "Image Hosting"),
        ("www.unknown-blog.example.org/post", "unknown-blog.example.org", "other"),
    ],
)
def test_domain_normalization_and_categorization(raw_domain, expected_host, expected_cat):
    assert normalize_domain(raw_domain) == expected_host
    assert categorize_domain(raw_domain) == expected_cat


def test_encode_domain_features_schema():
    feats, cats = encode_domain_features(["bbc.com", "", "i.redd.it", "example.org"])
    assert feats.shape == (4, len(DOMAIN_CATEGORIES))
    assert cats == ["News Publisher", "Unknown", "Image Hosting", "other"]
    assert np.all(feats.sum(axis=1) == 1.0)


def test_image_validation_rgb_grayscale_rgba_and_invalid(tmp_path):
    # RGB
    rgb = Image.new("RGB", (64, 64), (10, 20, 30))
    buf_rgb = io.BytesIO()
    rgb.save(buf_rgb, format="PNG")
    out_rgb = validate_and_open_image(buf_rgb.getvalue())
    assert out_rgb.mode == "RGB"
    assert out_rgb.size == (64, 64)

    # Grayscale ("L")
    gray = Image.new("L", (48, 48), 128)
    buf_gray = io.BytesIO()
    gray.save(buf_gray, format="PNG")
    out_gray = validate_and_open_image(buf_gray.getvalue())
    assert out_gray.mode == "RGB"

    # RGBA with transparency
    rgba = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
    buf_rgba = io.BytesIO()
    rgba.save(buf_rgba, format="PNG")
    out_rgba = validate_and_open_image(buf_rgba.getvalue())
    assert out_rgba.mode == "RGB"

    # Corrupt bytes / disguised file / missing file
    with pytest.raises(InvalidImageError):
        validate_and_open_image(b"not an image at all")
    with pytest.raises(InvalidImageError):
        validate_and_open_image(b"")
    bad_file = tmp_path / "fake.jpg"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(InvalidImageError):
        validate_and_open_image(bad_file)
    with pytest.raises(InvalidImageError):
        validate_and_open_image(tmp_path / "missing.jpg")
