"""Shared deterministic preprocessing for training and inference."""

from __future__ import annotations

import io
import math
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.constants import (
    DOMAIN_CATEGORIES,
    IMAGE_HOSTING_DOMAINS,
    MAX_RAW_TEXT_CHARS,
    NEWS_PUBLISHER_DOMAINS,
)


class InvalidImageError(ValueError):
    """Raised when an image input cannot be opened or decoded safely."""


class EmptyTextError(ValueError):
    """Raised when text input is empty or contains only whitespace."""


def normalize_text(text: object, max_chars: int = MAX_RAW_TEXT_CHARS) -> str:
    """Normalize text safely for tokenization across training and inference.

    Handles None, NaN, non-string types, Unicode compatibility forms, and
    excessive whitespace without altering semantic content.
    """
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    if not isinstance(text, str):
        text = str(text)

    normalized = unicodedata.normalize("NFKC", text)
    # Strip Reddit PhotoshopBattle submission prefix so raw titles match headline semantics
    normalized = re.sub(r"^\s*ps\s*battle\s*:\s*", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if len(normalized) > max_chars:
        normalized = normalized[:max_chars]
    return normalized


def validate_headline_text(text: object) -> str:
    """Validate and normalize user headline text, rejecting empty inputs."""
    cleaned = normalize_text(text)
    if not cleaned:
        raise EmptyTextError("Headline text is empty or contains only whitespace.")
    return cleaned


def normalize_domain(domain: object) -> str:
    """Normalize a source domain or URL to a bare lowercase hostname."""
    if domain is None:
        return ""
    if isinstance(domain, float) and math.isnan(domain):
        return ""
    raw = str(domain).strip().lower()
    if not raw or raw == "nan":
        return ""

    raw = re.sub(r"^https?://", "", raw)
    raw = raw.split("/")[0]
    raw = raw.split("?")[0]
    raw = raw.split("#")[0]
    raw = raw.split(":")[0]
    raw = raw.removeprefix("www.").strip()
    return raw


def categorize_domain(domain: object) -> str:
    """Map a normalized domain to the legacy 4-category domain taxonomy."""
    host = normalize_domain(domain)
    if not host:
        return "Unknown"
    if host in IMAGE_HOSTING_DOMAINS:
        return "Image Hosting"
    if host in NEWS_PUBLISHER_DOMAINS:
        return "News Publisher"
    return "other"


def encode_domain_features(domains: Sequence[object]) -> tuple[np.ndarray, list[str]]:
    """One-hot encode a sequence of domains in fixed DOMAIN_CATEGORIES order."""
    categories = [categorize_domain(d) for d in domains]
    matrix = np.zeros((len(categories), len(DOMAIN_CATEGORIES)), dtype=np.float32)
    cat_index = {cat: idx for idx, cat in enumerate(DOMAIN_CATEGORIES)}
    for row_idx, cat in enumerate(categories):
        matrix[row_idx, cat_index[cat]] = 1.0
    return matrix, categories


def validate_and_open_image(
    source: Union[str, Path, bytes, io.BytesIO, Image.Image, object],
) -> Image.Image:
    """Validate an image source and return a clean RGB PIL Image.

    Supports file paths, bytes, PIL images, and file-like upload objects.
    Raises InvalidImageError for corrupted, empty, or unsupported inputs.
    """
    if source is None:
        raise InvalidImageError("No image was provided.")

    if isinstance(source, Image.Image):
        img = source.copy()
        img.load()
        return _convert_to_rgb(img)

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file() or path.stat().st_size == 0:
                raise InvalidImageError(f"Image file not found or empty: {path}")
            data = path.read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            data = bytes(source)
        elif hasattr(source, "read"):
            if hasattr(source, "seek"):
                source.seek(0)
            data = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
        else:
            raise InvalidImageError(f"Unsupported image source type: {type(source).__name__}")

        if not data:
            raise InvalidImageError("Image payload is empty.")

        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()

        with Image.open(io.BytesIO(data)) as loaded:
            loaded.load()
            return _convert_to_rgb(loaded)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise InvalidImageError(f"Invalid or corrupted image file: {exc}") from exc


def _convert_to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL mode (including P/RGBA/LA/L) safely to RGB."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return img.convert("RGB")
